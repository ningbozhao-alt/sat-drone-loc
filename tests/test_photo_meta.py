import io
import math
import unittest

import numpy as np
from PIL import Image

from app.geo import gsd_m, select_zoom
from app.localize import _limit_query
from app.photo_meta import footprint_corners, pixel_offset_meters, read_photo_meta


def _jpeg_with_xmp() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (400, 200), (12, 24, 36)).save(buffer, format="JPEG")
    raw = buffer.getvalue()
    xmp = (
        b'<x:xmpmeta><rdf:Description '
        b'drone-dji:RelativeAltitude="+116.0" '
        b'drone-dji:CalibratedFocalLength="12787.7" '
        b'drone-dji:GimbalPitchDegree="-89.4" '
        b'drone-dji:GimbalYawDegree="0" '
        b'tiff:Model="FC6540"/></x:xmpmeta>'
    )
    return raw + xmp


class PhotoMetaTests(unittest.TestCase):
    def test_nadir_footprint_axes(self):
        lon, lat = 119.096, 31.858
        width, height, gsd = 100, 50, 1.0
        east, north = pixel_offset_meters(49.5, 0, width, height, gsd, 0)
        self.assertAlmostEqual(east, 0, places=6)
        self.assertGreater(north, 0)
        east, north = pixel_offset_meters(99, 24.5, width, height, gsd, 0)
        self.assertGreater(east, 0)
        self.assertAlmostEqual(north, 0, places=6)
        corners = footprint_corners(lon, lat, width, height, gsd, 0)
        self.assertEqual(len(corners), 4)
        self.assertGreater(corners[0][1], lat)
        self.assertGreater(corners[1][0], lon)

    def test_positive_roll_turns_image_up_clockwise(self):
        east, north = pixel_offset_meters(49.5, 0, 100, 50, 1.0, 0, -90, 90)
        self.assertGreater(east, 20)
        self.assertAlmostEqual(north, 0, delta=0.5)

    def test_forward_pitch_moves_center_along_heading(self):
        east, north = pixel_offset_meters(49.5, 24.5, 100, 50, 1.0, 0, -80, 0, 100)
        self.assertAlmostEqual(east, 0, delta=0.2)
        self.assertAlmostEqual(north, 100 * math.tan(math.radians(10)), delta=0.5)

    def test_xmp_without_gps(self):
        photo = read_photo_meta(_jpeg_with_xmp())
        self.assertFalse(photo["has_gps"])
        self.assertEqual(photo["camera"], "FC6540")
        self.assertAlmostEqual(photo["gsd_m"], 116.0 / 12787.7, places=6)
        self.assertAlmostEqual(photo["gimbal_pitch_deg"], -89.4)
        self.assertIsNone(photo["center"])

    def test_unreadable_bytes(self):
        photo = read_photo_meta(b"not-an-image")
        self.assertFalse(photo["has_gps"])
        self.assertIsNone(photo["gsd_m"])

    def test_finer_photo_selects_finer_zoom(self):
        west, south, east, north = 119.095, 31.857, 119.097, 31.859
        coarse = select_zoom(west, south, east, north)
        fine = select_zoom(west, south, east, north, target_gsd_m=0.009)
        lat = (south + north) / 2
        self.assertLess(gsd_m(lat, fine), gsd_m(lat, coarse))
        self.assertGreaterEqual(fine, coarse)

    def test_query_is_prescaled_to_mosaic_gsd(self):
        query = np.zeros((200, 400, 3), np.uint8)
        resized, factors = _limit_query(query, query_gsd_m=0.01, mosaic_gsd_m=0.25)
        self.assertLess(resized.shape[1], query.shape[1])
        self.assertAlmostEqual(factors[0], resized.shape[1] / query.shape[1])


if __name__ == "__main__":
    unittest.main()

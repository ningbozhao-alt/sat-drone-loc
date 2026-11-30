import unittest

from app.declination import ground_yaw, magnetic_declination


class DeclinationTests(unittest.TestCase):
    def test_eastern_china_is_west_of_true_north(self):
        declination = magnetic_declination(31.858, 119.097, 2026.9)
        self.assertLess(declination, -4)
        self.assertGreater(declination, -10)

    def test_denver_is_east_and_london_is_near_zero(self):
        self.assertGreater(magnetic_declination(39.74, -104.99, 2020.0), 6)
        self.assertLess(abs(magnetic_declination(51.5, -0.12, 2020.0)), 2)

    def test_ground_yaw_turns_toward_true_north(self):
        corrected = ground_yaw(-81.5, 31.858, 119.097, 2026.9)
        self.assertLess(corrected, -85)
        self.assertGreater(corrected, -92)
        self.assertEqual(ground_yaw(None, 31.858, 119.097, 2026.9), 0.0)

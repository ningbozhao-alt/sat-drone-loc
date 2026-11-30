import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app.photos import display_image, read_image_file, remember_path, store_photo


class PhotoPathTests(unittest.TestCase):
    def test_remember_and_read_original_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drone.jpg"
            Image.new("RGB", (32, 16), (8, 16, 24)).save(path, format="JPEG")
            before = list(Path(folder).iterdir())
            stored = remember_path(str(path))
            resolved, raw = read_image_file(stored)
            preview, media = display_image(resolved, raw, 8)
            after = list(Path(folder).iterdir())
            self.assertEqual(resolved, path.resolve())
            self.assertEqual(before, after)
            self.assertEqual(media, "image/jpeg")
            self.assertTrue(preview.startswith(b"\xff\xd8"))
            self.assertEqual(remember_path(str(Path(folder) / "missing.jpg")), str(Path(folder) / "missing.jpg"))
            self.assertEqual(remember_path(str(Path(folder) / "notes.txt")), "")

    def test_store_photo_keeps_one_copy(self):
        from app import photos
        from app.config import PHOTO_DIR
        photos.PHOTO_DIR = PHOTO_DIR
        with tempfile.TemporaryDirectory() as folder:
            photos.PHOTO_DIR = Path(folder)
            first = store_photo(b"same-bytes", "drone.jpg")
            second = store_photo(b"same-bytes", "drone.jpg")
            self.assertEqual(first, second)
            self.assertEqual(len(list(Path(folder).glob("*.jpg"))), 1)

    def test_missing_file_is_not_found(self):
        with self.assertRaises(FileNotFoundError):
            read_image_file(r"E:\no-such-photo.jpg")


if __name__ == "__main__":
    unittest.main()

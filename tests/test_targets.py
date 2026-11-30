import tempfile
import unittest
import uuid
from pathlib import Path

from app.targets import clear_targets, delete_target, list_targets, upsert_target


class TargetStoreTests(unittest.TestCase):
    def test_upsert_lists_newest_first_and_updates_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "targets.json"
            first = _item("东门")
            second = _item("桥")
            upsert_target(first, path)
            upsert_target(second, path)
            self.assertEqual([row["name"] for row in list_targets(path)], ["桥", "东门"])
            second["note"] = "北侧"
            upsert_target(second, path)
            rows = list_targets(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["note"], "北侧")
            self.assertEqual(rows[0]["image_path"], "")

    def test_image_path_is_kept_when_label_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            image = folder_path / "shot.jpg"
            image.write_bytes(b"not-used")
            # remember_path requires a real image suffix and existing file, but
            # it does not decode the image. A tiny file is enough.
            path = folder_path / "targets.json"
            item = _item("塔")
            item["image_path"] = str(image)
            upsert_target(item, path)
            item["note"] = "改备注"
            item["image_path"] = ""
            upsert_target(item, path)
            stored = list_targets(path)[0]
            self.assertEqual(stored["note"], "改备注")
            self.assertEqual(stored["image_path"], str(image.resolve()))

    def test_footprint_is_kept_when_omitted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "targets.json"
            item = _item("塔")
            item["footprint"] = [
                {"lon": 119.1, "lat": 31.8},
                {"lon": 119.2, "lat": 31.8},
                {"lon": 119.2, "lat": 31.9},
                {"lon": 119.1, "lat": 31.9},
            ]
            upsert_target(item, path)
            item["footprint"] = []
            item["note"] = "改备注"
            upsert_target(item, path)
            stored = list_targets(path)[0]
            self.assertEqual(len(stored["footprint"]), 4)
            self.assertEqual(stored["note"], "改备注")

    def test_delete_removes_copy_only_when_unused(self):
        from app import photos
        original = photos.PHOTO_DIR
        try:
            with tempfile.TemporaryDirectory() as folder:
                photos.PHOTO_DIR = Path(folder)
                image = Path(folder) / "copy.jpg"
                image.write_bytes(b"copy")
                path = Path(folder) / "targets.json"
                first = _item("塔")
                second = _item("桥")
                first["image_path"] = str(image)
                second["image_path"] = str(image)
                upsert_target(first, path)
                upsert_target(second, path)
                delete_target(first["id"], path)
                self.assertTrue(image.is_file())
                delete_target(second["id"], path)
                self.assertFalse(image.exists())
        finally:
            photos.PHOTO_DIR = original

    def test_delete_and_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "targets.json"
            item = _item("塔")
            upsert_target(item, path)
            self.assertTrue(delete_target(item["id"], path))
            self.assertFalse(delete_target(item["id"], path))
            upsert_target(item, path)
            clear_targets(path)
            self.assertEqual(list_targets(path), [])


def _item(name: str) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "name": name,
        "note": "",
        "lon": 116.39,
        "lat": 39.91,
        "kind": "target",
    }


if __name__ == "__main__":
    unittest.main()

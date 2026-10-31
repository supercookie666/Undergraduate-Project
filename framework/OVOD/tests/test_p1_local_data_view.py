from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_p1_local_data_view.py"
SPEC = importlib.util.spec_from_file_location("prepare_p1_local_data_view", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class LocalDataViewTest(unittest.TestCase):
    def test_maps_image_to_dataset_split_and_relative_path(self) -> None:
        self.assertEqual(
            MODULE.parse_image_path(_research_os.path.expandvars('${EXTERNAL_WORK}/view/images/train2017/a/b.jpg')),
            (_research_os.path.expandvars('${EXTERNAL_WORK}/view'), "train2017", "a/b.jpg"),
        )

    def test_uses_last_images_component(self) -> None:
        self.assertEqual(
            MODULE.parse_image_path("/tmp/images/archive/yolo/images/val2017/x.jpg"),
            ("/tmp/images/archive/yolo", "val2017", "x.jpg"),
        )

    def test_rejects_unsafe_or_unmappable_paths(self) -> None:
        values = [
            "relative/images/train/x.jpg",
            _research_os.path.expandvars('${EXTERNAL_WORK}/x.jpg'),
            _research_os.path.expandvars('${EXTERNAL_WORK}/train/../x.jpg'),
        ]
        for value in values:
            with self.subTest(value=value), self.assertRaises(MODULE.ViewError):
                MODULE.parse_image_path(value)

    def test_runtime_root_normalization_is_stable(self) -> None:
        root_a = Path("/tmp/job_a")
        root_b = Path("/tmp/job_b")
        first = MODULE.normalize_runtime_text(
            f"{root_a}/client/train.txt\n", root_a
        )
        second = MODULE.normalize_runtime_text(
            f"{root_b}/client/train.txt\n", root_b
        )
        self.assertEqual(first, second)
        self.assertEqual(first, "${P1_DATA_VIEW_ROOT}/client/train.txt\n")

    def test_image_list_count_is_exact_and_duplicates_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_list = Path(directory) / "images.txt"
            image_list.write_text("/a/images/train/a.jpg\n/b/images/train/b.jpg\n", encoding="utf-8")
            self.assertEqual(len(MODULE.read_nonempty_lines(image_list)), 2)
            image_list.write_text("/a/images/train/a.jpg\n/a/images/train/a.jpg\n", encoding="utf-8")
            with self.assertRaises(MODULE.ViewError):
                MODULE.read_nonempty_lines(image_list)


if __name__ == "__main__":
    unittest.main()

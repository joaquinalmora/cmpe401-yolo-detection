"""Checks the VisDrone conversion boundary before implementation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from prepare_data import DegenerateBox, convert_row, safe_extract


class PrepareDataTests(unittest.TestCase):
    def test_valid_box_and_ignored_region(self):
        self.assertEqual(convert_row('10,20,30,40,1,4,0,0', 100, 100), '3 0.250000 0.400000 0.300000 0.400000')
        self.assertIsNone(convert_row('10,20,30,40,0,0,0,0', 100, 100))

    def test_invalid_or_out_of_bounds_boxes_fail(self):
        for row in ('-1,20,30,40,1,4,0,0', '90,20,30,40,1,4,0,0', '10,20,30,40,1,11,0,0'):
            with self.subTest(row=row), self.assertRaises(ValueError):
                convert_row(row, 100, 100)

    def test_degenerate_box_has_distinct_failure_type(self):
        with self.assertRaises(DegenerateBox):
            convert_row('10,20,30,0,1,4,0,0', 100, 100)

    def test_archive_path_escape_is_rejected(self):
        with TemporaryDirectory() as temp:
            archive = Path(temp) / 'bad.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('../escape.txt', 'no')
            with self.assertRaises(ValueError):
                safe_extract(archive, Path(temp) / 'out', 1000)
            self.assertFalse((Path(temp) / 'escape.txt').exists())


if __name__ == '__main__':
    unittest.main()

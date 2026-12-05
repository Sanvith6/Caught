import struct
import tempfile
import unittest
from pathlib import Path

from pipeline.synthetic import generate


class SyntheticTraceTest(unittest.TestCase):
    def test_recurring_scan_share_and_key_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.bin"
            generate(17, 320_000, path)
            records = list(struct.iter_unpack("<QQIB", path.read_bytes()))
        scan_keys = [key for _, key, _, hint in records if hint == 2]
        get_keys = [key for _, key, _, hint in records if hint == 1]
        self.assertEqual(len(records), 320_000)
        self.assertEqual(len(scan_keys), 48_000)
        self.assertEqual(len(get_keys), 272_000)
        self.assertEqual(len(set(scan_keys)), 9_000)
        self.assertTrue(all(10_600 <= key < 19_600 for key in scan_keys))
        self.assertTrue(all(key < 10_600 for key in get_keys))
        core_share = sum(key < 600 for key in get_keys) / len(get_keys)
        self.assertTrue(0.78 < core_share < 0.82)
        warm_share = sum(600 <= key < 2_200 for key in get_keys) / len(get_keys)
        self.assertTrue(0.08 < warm_share < 0.12)
        self.assertEqual(scan_keys[0], scan_keys[9_000])
        self.assertEqual([hint for _, _, _, hint in records[32_500:32_510]], [2, 2, 2, 2, 1, 2, 2, 2, 2, 1])
        self.assertEqual([key for _, key, _, hint in records[32_500:32_510] if hint == 2], list(range(10_600, 10_608)))

    def test_pure_get_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.bin"
            second = Path(directory) / "second.bin"
            generate(17, 2_000, first, mode="pure-get")
            generate(17, 2_000, second, mode="pure-get")
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertTrue(all(hint == 1 for _, _, _, hint in struct.iter_unpack("<QQIB", first.read_bytes())))


if __name__ == "__main__":
    unittest.main()

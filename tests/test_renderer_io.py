"""Offline tests: python -m unittest discover tests"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rendering import render_tifxyz as R  # noqa: E402


def volume(d):
    v = R.RawVolume.__new__(R.RawVolume)
    v.base, v.sep, v.allowed, v.codec, v.dir = "x/", "/", None, None, d
    v.dtype, v.chunks, v._lock = np.dtype("u1"), (2, 2, 2), threading.Lock()
    v.n_fetched = v.n_cached = v.n_blocked = v.n_absent = 0
    v._Ny = v._Nx = 1
    return v


class ChunkCache(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.v = volume(t.name)

    def chunk(self, **kw):
        with mock.patch.object(R, "http_get", **kw) as g:
            return self.v._chunk((0, 0, 0)), g.call_count

    def test_network_failure_raises_and_is_not_cached(self):
        with self.assertRaises(TimeoutError):
            self.chunk(side_effect=TimeoutError())
        self.assertIsNotNone(self.chunk(return_value=bytes(range(8)))[0])

    def test_server_error_raises(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.chunk(side_effect=urllib.error.HTTPError("x", 503, "", {}, None))

    def test_404_is_absent_and_remembered(self):
        e = urllib.error.HTTPError("x", 404, "", {}, None)
        self.assertIsNone(self.chunk(side_effect=e)[0])
        self.assertEqual(self.chunk(return_value=b""), (None, 0))

    def test_old_zero_byte_cache_entry_is_refetched(self):
        open(self.v._path(0, 0, 0), "wb").close()
        self.assertIsNotNone(self.chunk(return_value=bytes(range(8)))[0])


class LocalMesh(unittest.TestCase):
    def test_local_folder_is_read_without_network(self):
        import tifffile
        with tempfile.TemporaryDirectory() as d:
            for i, a in enumerate("xyz"):
                m = np.full((2, 3), i + 1.0, "f4")
                m[0, 0] = -1
                tifffile.imwrite(os.path.join(d, a + ".tif"), m)
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump({"scale": [0.05, 0.05]}, fh)
            with mock.patch.object(R, "http_get", side_effect=AssertionError):
                pts, meta = R.load_tifxyz(d)
        self.assertEqual(pts.shape, (2, 3, 3))
        self.assertTrue(np.isnan(pts[0, 0]).all())
        self.assertEqual(list(pts[1, 1]), [1, 2, 3])
        self.assertEqual(meta["scale"], [0.05, 0.05])


class LargestRectangle(unittest.TestCase):
    def test_box(self):
        from scripts.judge_ink_map import largest_rectangle
        ok = np.zeros((6, 8), bool)
        ok[1:5, 2:7] = True
        ok[0, 0] = True
        self.assertEqual(largest_rectangle(ok), (1, 5, 2, 7))


if __name__ == "__main__":
    unittest.main()

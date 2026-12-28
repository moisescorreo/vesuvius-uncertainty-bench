"""Offline tests: python -m unittest discover tests"""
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


if __name__ == "__main__":
    unittest.main()

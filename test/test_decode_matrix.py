"""
Decode matrix test for bslz4_to_sparse -- works on Python 2.7 and 3.x.

It reads a small pre-generated fixture (test/matrix.h5 + test/matrix.json,
both gitignored, produced by ``python3 test/make_testcases.py matrix``) and
decodes each chunk by raw (byte offset, length) from the index.  It never
hands a compressed chunk to h5py: on Python 2.7 the last supporting h5py
(2.10) has no get_chunk_info and read_direct_chunk returns an array()
string repr (garbage).  This file therefore runs identically on 2.7 and 3.x.

A missing fixture fails the run, never skips it: generate it first (Python 3;
CI makes it once in its "fixture" job and hands it to every test job).
"""

from __future__ import absolute_import, division, print_function

import json
import os
import sys

_path = os.environ.get("BSLZ4_TO_SPARSE_PATH")
if _path:
    sys.path.insert(0, _path)

import numpy as np
import pytest

from bslz4_to_sparse import chunk2sparse, chunk2sparseCSC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_PATH = os.path.join(REPO_ROOT, "test", "matrix.json")
H5_PATH = os.path.join(REPO_ROOT, "test", "matrix.h5")

_DTYPES = {
    "u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "u64": np.uint64,
    "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64,
    "f32": np.float32, "f64": np.float64,
}


def _load_index():
    if not (os.path.exists(INDEX_PATH) and os.path.exists(H5_PATH)):
        return None
    with open(INDEX_PATH, "r") as fp:
        return json.load(fp)


_INDEX = _load_index()

if _INDEX is None:
    def test_missing_decode_matrix_fixture():
        pytest.fail(
            "decode matrix fixture absent; run: python3 test/make_testcases.py matrix")
else:
    _ENTRIES = _INDEX["chunks"]

    @pytest.mark.parametrize("entry", _ENTRIES, ids=lambda e: e["name"])
    def test_decode_matrix_chunk(entry):
        with open(H5_PATH, "rb") as fh:
            fh.seek(entry["offset"])
            chunk = fh.read(entry["length"])
        assert len(chunk) == entry["length"], "short read"

        dtype = _DTYPES[entry["dtype"]]
        cut = entry["cut"]
        rows = entry["rows"]
        cols = entry["cols"]
        codec = entry["codec"]

        mask = np.ones((rows, cols), np.uint8)
        c2s = chunk2sparse(mask, dtype=dtype, codec=codec)
        npx, (vals, adrs) = c2s(chunk, cut)

        got = {}
        for k in range(npx):
            got[int(adrs[k])] = vals[k].item()
        expected = dict((int(i), v) for i, v in entry["nonzero"])

        assert npx == len(expected), (entry["name"], npx, len(expected))
        assert got == expected, (entry["name"], got, expected)

    def _make_tiny_csc(npix, nbin, seed=7):
        """A minimal self-contained csc: 1 entry/pixel, weight 1.0, so that
        sum(powder) == sum(masked image).  Mirrors test_dot._make_tiny_csc but
        keeps this file's only hard deps at numpy (no pyFAI/scipy).  Uses
        RandomState for numpy<1.17 (py2.7) compatibility."""
        class _CSC:
            pass
        rng = np.random.RandomState(seed)
        csc = _CSC()
        csc.indptr = np.arange(npix + 1, dtype=np.uint32)
        csc.indices = rng.randint(0, nbin, size=npix).astype(np.uint32)
        csc.data = np.ones(npix, dtype=np.float32)
        csc.shape = (nbin,)
        return csc

    @pytest.mark.parametrize("entry", _ENTRIES, ids=lambda e: e["name"])
    def test_decode_matrix_csc(entry):
        with open(H5_PATH, "rb") as fh:
            fh.seek(entry["offset"])
            chunk = fh.read(entry["length"])
        assert len(chunk) == entry["length"], "short read"

        dtype = _DTYPES[entry["dtype"]]
        cut = entry["cut"]
        rows = entry["rows"]
        cols = entry["cols"]
        codec = entry["codec"]

        mask = np.ones((rows, cols), np.uint8)
        npix = mask.size
        csc = _make_tiny_csc(npix, nbin=8)
        expected = dict((int(i), v) for i, v in entry["nonzero"])
        ref_sum = float(sum(expected.values()))

        # Both routes must agree with the same reference.
        for route in ("dense", "sparse"):
            c2sc = chunk2sparseCSC(mask, csc, dtype=dtype, codec=codec,
                                   pipeline={"route": route})
            npx_arr, (vals, adrs), powder = c2sc.multi([chunk], cut)
            # batch-of-1: unwrap the length-1 npx and the (1, npix) buffers
            npx = int(npx_arr[0])
            vals = vals[0]
            adrs = adrs[0]
            powder = powder[0]

            got = {}
            for k in range(npx):
                got[int(adrs[k])] = vals[k].item()
            assert npx == len(expected), (entry["name"], route, npx, len(expected))
            assert got == expected, (entry["name"], route, got, expected)
            # 1 entry/pixel, weight 1.0 => powder integrates the whole
            # masked frame, so sum(powder) == sum of the >cut pixels.
            assert abs(float(powder.sum()) - ref_sum) <= 1e-6 * max(1.0, abs(ref_sum)), (
                entry["name"], route, float(powder.sum()), ref_sum)

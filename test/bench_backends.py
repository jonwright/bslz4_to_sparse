"""
Time each untranspose value this machine can run (describe()), against scalar.

The backends differ only in the bit/byte de-shuffle kernel, so this is the
measurement that says whether a SIMD one is worth having on this machine:
the values are b._pipeline.NAMES["untranspose"]: lowplanes-vbmi, -avx2, -vsx
and -c (the low-planes kernels), neoshuf (x86-only internally), neon (aarch64)
and scalar.

Run directly: python3 bench_backends.py
"""

from __future__ import absolute_import, division, print_function

import os
import sys
import timeit


def bitshuffle(nelems=0, cname="lz4", clevel=3):
    """The kwargs h5py.create_dataset takes for a bitshuffle chunk, from the raw HDF5 filter
    parameters (hdf5plugin 2.3.2's Bitshuffle has no cname/clevel)."""
    if cname == "zstd":  # TypeError from an hdf5plugin without zstd (2.3.2 would write lz4)
        import hdf5plugin

        return hdf5plugin.Bitshuffle(nelems=nelems, cname="zstd", clevel=clevel)
    return dict(compression=32008, compression_opts=(nelems, {"none": 0, "lz4": 2}[cname]))

import h5py
import hdf5plugin
import numpy as np

path = os.environ.get("BSLZ4_TO_SPARSE_PATH")
if path:
    sys.path.insert(0, path)
import bslz4_to_sparse as bslz4

print("Running from", bslz4.__file__)

SHAPE = (32, 1024, 1024)  # (nframes, ni, nj)
DTYPE = np.uint16
MU = 0.01  # sparse, like real detector frames
FNAME = "bench_backends.h5"
REPEATS = 3

if not os.path.exists(FNAME):
    rng = np.random.RandomState(12345)
    ary = rng.poisson(lam=MU, size=SHAPE).astype(DTYPE)
    with h5py.File(FNAME, "w") as f:
        f.create_dataset("data", data=ary, chunks=(1, SHAPE[1], SHAPE[2]),
                         **bitshuffle(nelems=0, cname="lz4"))

with h5py.File(FNAME, "r") as f:
    ds = f["data"]
    chunks = [bslz4.read_direct_chunk(ds, (i, 0, 0))[1] for i in range(SHAPE[0])]

mask = np.ones(SHAPE[1:], np.uint8)


def _timed(c2sm):
    t0 = timeit.default_timer()
    c2sm(chunks, 0)
    return timeit.default_timer() - t0


def time_backend(name):
    """Best of REPEATS, per frame, in ms. Best rather than mean: the
    interesting number is the kernel, not the scheduler."""
    c2sm = bslz4.chunk2sparse(mask, dtype=DTYPE, pipeline={"untranspose": name}).multi
    c2sm(chunks, 0)  # warmup
    return min(_timed(c2sm) for _ in range(REPEATS)) / SHAPE[0] * 1e3


results = {name: time_backend(name)
           for _i, name, ok, _need in bslz4.describe()["untranspose"]
           if ok and (DTYPE == np.uint16 or not name.startswith("lowplanes"))}

base = results.get("scalar")
print("\n%-8s %10s %9s" % ("backend", "ms/frame", "vs scalar"))
for name, ms in sorted(results.items(), key=lambda kv: kv[1]):
    speedup = "%.2fx" % (base / ms) if base else "-"
    print("%-8s %10.4f %9s" % (name, ms, speedup))

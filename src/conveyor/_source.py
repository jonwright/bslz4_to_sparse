"""Cut files into units: the unit of work of the conveyor.

The byte range of every chunk comes from the sidecar index (_index.py), so reading needs no HDF5.
harvest=True reads missing ones from HDF5 instead, serially (h5py takes a global lock, so threads
would gain nothing)."""

from __future__ import absolute_import, division, print_function

import errno

from ._files import not_found
from ._index import read_index, harvest as harvest_index, StaleIndex


class WorkUnit(object):
    """A unit of work (nothing to do with pyFAI's radial units): consecutive frames of one file that
    one worker reads and decodes.  file[start:start+span] holds frames frame0..frame0+n-1, the chunk
    of frame frame0+i at offsets[i] (relative to start), lengths[i] bytes long; nfile is the number
    of frames in the whole file."""

    __slots__ = ("file", "path", "frame0", "n", "nfile", "start", "span", "offsets", "lengths")


def make_work_units(paths, dset, max_unit_bytes=256 << 20, index_dir=None, harvest=False):
    """(units, frame shape, dtype): the work of reading and decoding the files, cut into WorkUnits.
    A unit is as many consecutive frames of one file as fit in max_unit_bytes (bytes of the
    compressed file, the input, not of any output), the whole file when it fits: a read is one large
    contiguous request, and a unit is seconds of work, so workers synchronise with the rest about
    once a second.  Where the chunks lie is read from each file's sidecar index (see read_index: written
    by write_index, or by the shim while the file is being written).

    index_dir  where the sidecar indexes are kept (None: beside each file)
    harvest    when a file has no sidecar, or one that cannot be used (not stale: that raises), read
               its index from HDF5 instead of raising"""
    idx = []
    for p in paths:
        try:
            ix = read_index(p, index_dir)
        except StaleIndex:
            raise
        except ValueError:  # a list that cannot be used (the shim's first format, 4-D, ...)
            if not harvest:
                raise
            ix = harvest_index(p, dset)
        except (IOError, OSError) as e:
            if not not_found(e):
                raise
            if not harvest:
                raise IOError(  # FileNotFoundError on Python 3
                    errno.ENOENT,
                    "no chunk index for %s: build it with tools/index_chunks.py, or pass "
                    "harvest=True (reads it from HDF5)" % p,
                )
            ix = harvest_index(p, dset)
        if ix.dataset != dset:
            raise ValueError("%s: the index is for dataset %r, not %r" % (p, ix.dataset, dset))
        idx.append(ix)
    shape, dtype = idx[0].shape[1:], idx[0].dtype
    out = []
    for fi, (p, ix) in enumerate(zip(paths, idx)):
        if ix.shape[1:] != shape or ix.dtype != dtype:
            raise ValueError("%s: shape or dtype differs from the first file" % p)
        off, ln = ix.offsets, ix.lengths
        f0 = 0
        while f0 < len(off):
            n = 1
            while f0 + n < len(off) and off[f0 + n] + ln[f0 + n] - off[f0] <= max_unit_bytes:
                n += 1
            u = WorkUnit()
            u.file, u.path, u.frame0, u.n, u.nfile = fi, p, f0, n, len(off)
            u.start = int(off[f0])
            u.span = int(off[f0 + n - 1] + ln[f0 + n - 1] - off[f0])
            u.offsets = off[f0 : f0 + n] - off[f0]
            u.lengths = ln[f0 : f0 + n]
            out.append(u)
            f0 += n
    return out, shape, dtype

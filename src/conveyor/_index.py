"""The chunk index: where each frame's compressed chunk lies in an HDF5 file, kept beside it.

HDF5 stores this index as B-tree nodes spread through the file, so finding it takes dozens of small
scattered reads and the HDF5 library (and h5py's global lock).  The sidecar keeps it flat, once per
file: reading it needs neither.

    <file>.chunks, or <index_dir>/<path with / replaced by __>.chunks

It is the text file the LD_PRELOAD shim sidecarshim.so (SideCarShim) appends to while Lima writes the
data file, one line per chunk, so a file can be read while it is being written; write_index writes the
same from harvest() for any other file.  It is a SPEC file holding one scan (PyMca and silx.io.specfile
read it):

    #F /data/scan.h5
    #S 1 /entry/data
    #D Sat Dec  5 10:00:00 2026
    #UH5 dtype=<u2 shape=1000,2048,2048 chunks=1,2048,2048 filters=32008:0,4,2,0,2
    #N 3
    #L position  nbytes  offset0
    <byte offset> <byte length> <frame>
    ...
    #C indexed size=<data file bytes> mtime_ns=<data file mtime>

The last line is written only by write_index (the data file's size and modification time when
harvested): an index with it is stale, and refused, when they no longer match, to within a microsecond
(Python 2 has only a float st_mtime, and an index may be written by one Python and read by the other).
The shim's lists have no such line and are taken as they are: the shim empties a list when Lima creates
its data file again, and the decoders refuse a chunk whose stored size is not the frame's.  A shim list
belongs to the writer and is only read here; where one is incomplete (the shim stopped logging), write
an index from HDF5 under an index_dir, which read_index looks in first.

The sidecars of earlier versions, the binary <file>.bslz4idx (b"BSLZ4IDX", a uint32 length H, H bytes
of UTF-8 JSON, zero padding to a multiple of 8, nframes int64 offsets, nframes int32 lengths), are still
read where a file has no .chunks; nothing writes them now.

Only harvest() touches HDF5 (through h5py, once per file, offline); everything else is numpy."""

from __future__ import absolute_import, division, print_function

import json
import os
import struct
import time

import numpy as np

from ._files import makedirs, not_found, replace

SUFFIX = ".chunks"
OLD_SUFFIX, OLD_MAGIC, OLD_VERSION = ".bslz4idx", b"BSLZ4IDX", 1  # the binary sidecar, read only
BSHUF_H5FILTER = 32008
LABELS = "position  nbytes  offset0"  # the #L line of a list of (1, ni, nj) chunks
INDEXED = b"#C indexed "  # the last line of an index write_index made


def mtime_ns(st):
    """The modification time of an os.stat result in integer nanoseconds: st_mtime_ns where the
    Python has it, else (Python 2) from the float st_mtime, within about 0.2 microseconds."""
    ns = getattr(st, "st_mtime_ns", None)
    return ns if ns is not None else int(round(st.st_mtime * 1e9))


# How far the recorded mtime may be from mtime_ns(os.stat(path)), in ns: whichever Python wrote it,
# or reads it now, may have had only the float st_mtime.
MTIME_SLACK_NS = 1000


class StaleIndex(ValueError):
    """The sidecar does not describe the data file as it is now."""


class Index(object):
    """shape (nframes, ni, nj) of the frames stored (meta["declared_nframes"] is what HDF5 says;
    fewer when the acquisition stopped early), dtype, codec (CODEC_LZ4 / CODEC_ZSTD), offsets
    int64[nframes], lengths int32[nframes] (bytes of each frame's chunk in the file), dataset, meta
    (the header)."""

    def __init__(self, meta, offsets, lengths):
        self.meta = meta
        self.dataset = meta["dataset"]
        self.shape = tuple(meta["shape"])
        self.dtype = np.dtype(meta["dtype"])
        self.codec = meta["codec"]
        self.offsets, self.lengths = offsets, lengths


def sidecar_path(path, index_dir=None):
    """Where the chunk index (.chunks) of the data file `path` is kept: beside it, or under `index_dir`."""
    path = os.path.abspath(path)
    if index_dir is None:
        return path + SUFFIX
    drive, rest = os.path.splitdrive(path)  # drive: "" on POSIX, "C:" or a UNC share on Windows
    parts = [p for p in (drive.replace(":", "") + "/" + rest).replace(os.sep, "/").split("/") if p]
    return os.path.join(index_dir, "__".join(parts) + SUFFIX)


def filter_string(ds):
    """The filter pipeline of an h5py dataset as the chunk lists write it: <filter id>[:<cd_values>],
    separated by ';', in HDF5's order (e.g. 32008:0,4,2,0,2)."""
    plist = ds.id.get_create_plist()
    out = []
    for i in range(plist.get_nfilters()):
        fid, _flags, values, _name = plist.get_filter(i)
        out.append("%d" % fid + (":" + ",".join("%d" % v for v in values) if len(values) else ""))
    return ";".join(out)


def harvest(path, dset):
    """Read the chunk index of the HDF5 file path (h5py, once, serially).  Returns an Index: where each
    frame's compressed chunk lies in the file (.offsets, bytes from the start; .lengths) and what
    the frames are (.shape, .dtype, .codec).  Nothing is written: see write_index."""
    import h5py

    import bslz4_to_sparse as b

    st = os.stat(path)
    with h5py.File(path, "r") as h:
        ds = h[dset]
        if ds.chunks is None or len(ds.chunks) != 3 or ds.chunks[0] != 1:
            raise ValueError("%s: needs one frame per chunk, got chunks=%r" % (path, ds.chunks))
        n = ds.shape[0]
        off = np.zeros(n, np.int64)
        ln = np.zeros(n, np.int32)
        seen = np.zeros(n, bool)

        try:
            found = b.locate_chunks(ds)  # refuses a chunk without bitshuffle
        except ValueError as e:
            raise ValueError("%s: %s" % (path, e))
        for i, (o, size) in found.items():
            off[i], ln[i], seen[i] = o, size, True
        stored = int(seen.sum())
        if (
            stored < n
        ):  # an acquisition stopped early: HDF5 declares n frames, only a prefix was written
            if seen[:stored].all():
                off, ln = off[:stored], ln[:stored]
            else:
                raise ValueError(
                    "%s: %d of %d frames have no stored chunk and they are not all at the end"
                    % (path, n - stored, n)
                )
        meta = dict(
            dataset=dset,
            shape=[stored] + list(ds.shape[1:]),
            dtype=ds.dtype.str,
            chunks=list(ds.chunks),
            codec=int(b.detect_codec(ds)),
            file_size=st.st_size,
            file_mtime_ns=mtime_ns(st),
            nframes=stored,
            declared_nframes=n,
            filters=filter_string(ds),
        )
    return Index(meta, off, ln)


def write_index(index, path, index_dir=None):
    """Write an Index (from harvest) to the sidecar of the data file `path` (see sidecar_path), so that
    every later run finds the chunks without HDF5; returns its path.  It ends with the "indexed" line
    (the data file's size and modification time when harvested): read_index finds it stale when the
    file changes.  Written under a temporary name and renamed, so a reader never sees half of it."""
    m = index.meta
    if m.get("filters") is None or m.get("file_size") is None:
        raise ValueError("write_index needs an Index from harvest (with the filters, file size and mtime)")
    head = [
        "#F %s" % os.path.abspath(path),
        "#S 1 %s" % m["dataset"],
        "#D %s" % time.ctime(),
        "#UH5 dtype=%s shape=%s chunks=%s filters=%s"
        % (index.dtype.str, ",".join("%d" % v for v in [m["declared_nframes"]] + list(index.shape[1:])),
           ",".join("%d" % v for v in m["chunks"]), m["filters"]),
        "#N 3",
        "#L " + LABELS,
    ]
    lines = ["%d %d %d" % (o, l, i) for i, (o, l) in enumerate(zip(index.offsets.tolist(), index.lengths.tolist()))]
    lines.append("#C indexed size=%d mtime_ns=%d" % (m["file_size"], m["file_mtime_ns"]))
    out = sidecar_path(path, index_dir)
    if index_dir is not None:
        makedirs(index_dir)
    tmp = "%s.tmp%d" % (out, os.getpid())
    with open(tmp, "wb") as f:
        f.write(("\n".join(head + lines) + "\n").encode("utf-8"))
    replace(tmp, out)
    return out


def _find_list(path, index_dir=None):
    """The .chunks of path under index_dir, else beside the file (where the shim writes it); None."""
    for where in [index_dir] if index_dir is None else [index_dir, None]:
        sc = sidecar_path(path, where)
        if os.path.exists(sc):
            return sc
    return None


def _codec_of_filters(filters, where):
    """CODEC_LZ4 or CODEC_ZSTD from a chunk list's filters= (bitshuffle alone, cd_values[4] its codec)."""
    parts = [p.partition(":") for p in filters.split(";")] if filters else []
    if len(parts) != 1 or parts[0][0] != "%d" % BSHUF_H5FILTER:
        raise ValueError("%s: needs the bitshuffle filter alone, got filters=%s" % (where, filters))
    values = parts[0][2].split(",")
    codec = int(values[4]) if len(values) > 4 else -1
    if codec not in (2, 3):  # CODEC_LZ4, CODEC_ZSTD
        raise ValueError("%s: bitshuffle without lz4 or zstd, filters=%s" % (where, filters))
    return codec


def read_index(path, index_dir=None, check=True):
    """Load the chunk index of path (an Index) from its .chunks, under index_dir or else beside the
    file (where the shim writes it), else from an old binary .bslz4idx.  The frames are 0..n-1
    up to the first frame without a line, or whose chunk ends past the data file's current end (on NFS a
    line can be seen before its bytes); the list may still be growing.  A frame with two lines: the
    later one.  A last line without its newline is still being written and left out.  check=True
    refuses (StaleIndex) an index whose "indexed" last line (write_index) no longer matches the data
    file; a list without one (the shim's) is not checked.  IOError (FileNotFoundError) when there is no list; ValueError
    for one that is not a list of (1, ni, nj) bitshuffle chunks."""
    sc = _find_list(path, index_dir)
    if sc is None:
        return _read_bslz4idx(path, index_dir, check)
    with open(sc, "rb") as f:
        raw = f.read().replace(b"\r\n", b"\n")  # a list written in text mode on Windows
    raw = raw[: raw.rfind(b"\n") + 1]
    at = raw.find(b"\n#L ")
    if not raw.startswith(b"#F ") or at < 0 or raw.find(b"\n", at + 1) < 0:
        raise ValueError("%s: not a chunk list (no #F ... #L header)" % sc)
    end = raw.index(b"\n", at + 1) + 1
    head, fields = {}, {}
    for line in raw[:end].decode("utf-8").split("\n"):
        key, _, value = line.partition(" ")
        if key == "#UH5":
            fields.update(f.split("=", 1) for f in value.split())
        else:
            head[key] = value
    scan = head.get("#S", "").split(" ", 1)
    if scan[0] != "1" or len(scan) < 2 or head.get("#L") != LABELS:
        raise ValueError("%s: needs scan 1 with columns %r (one frame per chunk), got %r"
                         % (sc, LABELS, head.get("#L")))
    try:
        shape = [int(v) for v in fields["shape"].split(",")]
        chunks = [int(v) for v in fields["chunks"].split(",")]
        dtype, filters = np.dtype(str(fields["dtype"])), fields["filters"]
    except (KeyError, ValueError, TypeError):
        raise ValueError("%s: #UH5 needs dtype, shape, chunks and filters, got %r" % (sc, fields))
    if len(shape) != 3 or chunks != [1] + shape[1:]:
        raise ValueError("%s: needs one frame per chunk, got shape=%r chunks=%r" % (sc, shape, chunks))
    codec = _codec_of_filters(filters, sc)

    tail = raw[raw.rfind(b"\n", 0, len(raw) - 1) + 1 :]
    indexed = dict(f.split("=", 1) for f in tail[11:].decode("utf-8").split()) if tail.startswith(INDEXED) else {}
    body = raw[end:]
    if b"#" in body:  # comment lines, the "indexed" line among them
        body = b"".join(line + b"\n" for line in body.split(b"\n") if line and not line.startswith(b"#"))
    nlines = body.count(b"\n")
    rows = np.fromstring(body, np.int64, sep=" ") if nlines else np.zeros(0, np.int64)
    if rows.size != 3 * nlines:
        raise ValueError("%s: a chunk line is not three integers" % sc)
    rows = rows.reshape(nlines, 3)
    frames, last = np.unique(rows[::-1, 2], return_index=True)  # each frame's last line
    pick = nlines - 1 - last
    gaps = np.flatnonzero(frames != np.arange(len(frames)))
    n = int(gaps[0]) if gaps.size else len(frames)
    off, ln = rows[pick[:n], 0], rows[pick[:n], 1]
    st = os.stat(path)
    past = np.flatnonzero(off + ln > st.st_size)
    if past.size:
        n = int(past[0])
        off, ln = off[:n], ln[:n]
    size = int(indexed["size"]) if "size" in indexed else None
    mt = int(indexed["mtime_ns"]) if "mtime_ns" in indexed else None
    if check and size is not None:
        now = mtime_ns(st)
        if st.st_size != size or mt is None or abs(now - mt) > MTIME_SLACK_NS:
            raise StaleIndex(
                "%s was written for a file of %d bytes modified at %s; %s is %d bytes, modified at %d"
                % (sc, size, mt, path, st.st_size, now)
            )
    meta = dict(
        dataset=scan[1],
        shape=[n] + shape[1:],
        dtype=dtype.str,
        chunks=chunks,
        codec=codec,
        file_size=size,
        file_mtime_ns=mt,
        nframes=n,
        declared_nframes=shape[0],
        filters=filters,
    )
    return Index(meta, off.astype(np.int64), ln.astype(np.int32))


def _read_bslz4idx(path, index_dir=None, check=True):
    """read_index for the binary sidecar of earlier versions (<file>.bslz4idx).  IOError
    (FileNotFoundError) when there is none."""
    sc = sidecar_path(path, index_dir)[: -len(SUFFIX)] + OLD_SUFFIX
    with open(sc, "rb") as f:
        raw = f.read()
    if raw[:8] != OLD_MAGIC:
        raise ValueError("%s is not a bslz4 chunk index" % sc)
    (hlen,) = struct.unpack("<I", raw[8:12])
    meta = json.loads(raw[12 : 12 + hlen].decode("utf-8"))
    if meta.get("version") != OLD_VERSION:
        raise ValueError("%s: index version %r, this reads %d" % (sc, meta.get("version"), OLD_VERSION))
    n = meta["nframes"]
    start = (12 + hlen + 7) // 8 * 8
    if len(raw) != start + 12 * n:
        raise ValueError("%s: truncated or corrupt (%d bytes for %d frames)" % (sc, len(raw), n))
    off = np.frombuffer(raw, "<i8", n, start).astype(np.int64)
    ln = np.frombuffer(raw, "<i4", n, start + 8 * n).astype(np.int32)
    if check:
        st = os.stat(path)
        mt = mtime_ns(st)
        if st.st_size != meta["file_size"] or abs(mt - meta["file_mtime_ns"]) > MTIME_SLACK_NS:
            raise StaleIndex(
                "%s was written for a file of %d bytes modified at %d; %s is %d bytes, "
                "modified at %d"
                % (sc, meta["file_size"], meta["file_mtime_ns"], path, st.st_size, mt)
            )
    return Index(meta, off, ln)

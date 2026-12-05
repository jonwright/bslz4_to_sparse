#!/usr/bin/env python3
"""
Build the bslz4_to_sparse native .so/.pyd directly.

The extension is treated as package data (see setup.py), so we compile it
ourselves with the platform toolchain and drop the result into the package
source dir (src/).  This replaces setuptools' build_ext and lets the same
script do native builds, cross-compiles (set CC/CXX to a cross toolchain and
pass --target-platform), and MSVC on Windows.

Usage:
  # native (host platform)
  python3 tools/build_extension.py

  # cross-compile for aarch64
  CC=aarch64-linux-gnu-gcc CXX=aarch64-linux-gnu-g++ \
    python3 tools/build_extension.py --target-platform linux_aarch64

  # output somewhere other than src/ (e.g. a staging dir for a wheel)
  python3 tools/build_extension.py --out /tmp/pkg/bslz4_to_sparse

  # extra flags for every compile / the link (gcc-style drivers), e.g. PGO
  BSLZ4_EXTRA_CFLAGS="-fprofile-generate" BSLZ4_EXTRA_LDFLAGS="-fprofile-generate" \
    python3 tools/build_extension.py --out ...

pip runs this with the Python it installs for, so it is in the Python 2.7/3 subset (AGENTS.md 6).
"""
from __future__ import absolute_import, division, print_function

import argparse
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
C2PY_RUNTIME = os.path.join(REPO, "c2py_runtime")

sys.path.insert(0, os.path.join(REPO, "src"))
from c2py_loader import _platform_key  # noqa: E402


def _makedirs(d):
    if not os.path.isdir(d):
        os.makedirs(d)


def _sources():
    s = [
        "src/bslz4_to_sparse_wrapper.c",
        os.path.join(C2PY_RUNTIME, "c2py_runtime.c"),
        "src/bslz4_to_sparse.c",
        "src/pipeline/driver.c",
        "src/pipeline/registry.c",
        "src/steps/kernels.cpp",
        "kcb/src/bitshuffle.c",
        "bitshuffle/src/bitshuffle_core.c",
        "bitshuffle/src/iochain.c",
        "lz4/lib/lz4.c",
    ]
    s = [os.path.join(REPO, x) for x in s]
    s += sorted(glob.glob(os.path.join(REPO, "zstd", "lib", "common", "*.c")))
    s += sorted(glob.glob(os.path.join(REPO, "zstd", "lib", "decompress", "*.c")))
    return s


def _include_dirs():
    return [
        C2PY_RUNTIME,
        os.path.join(REPO, "lz4", "lib"),
        os.path.join(REPO, "kcb", "src"),
        os.path.join(REPO, "bitshuffle", "src"),
        os.path.join(REPO, "zstd", "lib"),
    ]


def _rel(path):
    return os.path.relpath(path, REPO).replace(os.sep, "/")


# (submodule, the one source its patches/<lib>/*.patch apply to)
_PATCHED = (  # kcb: function-pointer dispatch on Windows, which has no ifunc
            ("kcb", "kcb/src/bitshuffle.c"),)


def _patch_files(lib):
    """patches/<lib>/*.patch, in order: applied to the submodule's sources at
    build time (the submodule itself stays at the upstream commit)."""
    return sorted(glob.glob(os.path.join(REPO, "patches", lib, "*.patch")))


def _apply_patches(src, patches, out):
    """Write `src` with the unified-diff hunks for its basename from `patches`
    applied to `out`.  Strict: every hunk's context must match exactly (near
    its stated line), or the build stops -- a submodule bump that no longer
    takes the patch must be noticed."""
    # Universal newlines: a CRLF checkout (core.autocrlf on Windows) of the
    # patch or the source must still match.
    # latin-1: any byte reads and writes back unchanged, whatever the locale.
    with io.open(src, "r", encoding="latin-1") as f:
        lines = f.read().split("\n")
    name = os.path.basename(src)
    for pf in patches:
        with io.open(pf, "r", encoding="latin-1") as f:
            plines = f.read().split("\n")
        i, active = 0, False
        while i < len(plines):
            l = plines[i]
            if l.startswith("+++ "):
                active = l[4:].strip().split("/")[-1] == name
            elif l.startswith("@@") and active:
                start = int(re.match(r"@@ -(\d+)", l).group(1)) - 1
                old, new = [], []
                i += 1
                while i < len(plines) and not plines[i].startswith(("@@", "diff ", "--- ")) \
                        and plines[i] != "-- ":                     # format-patch signature

                    h = plines[i]
                    if h.startswith(" ") or h == "":
                        old.append(h[1:]); new.append(h[1:])
                    elif h.startswith("-"):
                        old.append(h[1:])
                    elif h.startswith("+"):
                        new.append(h[1:])
                    i += 1
                while old and new and old[-1] == "" and new[-1] == "":     # trailing blank of the patch file
                    old.pop(); new.pop()
                hits = [k for k in range(max(0, start - 200), min(len(lines), start + 200))
                        if lines[k:k + len(old)] == old]
                if len(hits) != 1:
                    raise SystemExit("patch %s does not apply to %s (hunk at line %d: %d matches)"
                                     % (os.path.basename(pf), src, start + 1, len(hits)))
                k = hits[0]
                lines[k:k + len(old)] = new
                continue
            i += 1
    with io.open(out, "w", encoding="latin-1", newline="") as f:
        f.write("\n".join(lines))
    return out


def _digest_files():
    """Every compiled source and every header next to one, sorted (and the
    patches applied at build time)."""
    files = set(_sources())
    for lib, _ in _PATCHED:
        files.update(_patch_files(lib))
    src = os.path.join(REPO, "src")
    for d in [src, os.path.join(src, "pipeline"), os.path.join(src, "steps")] + _include_dirs():
        for pat in ("*.h", "*.hpp"):
            files.update(glob.glob(os.path.join(d, pat)))
    return sorted(files, key=_rel)


def source_digest():
    """sha256 over _digest_files(), names and contents.

    Identifies the code inside a .so independently of git (sdists have no
    .git), so a build can be matched to a source tree byte for byte.
    """
    h = hashlib.sha256()
    for f in _digest_files():
        with open(f, "rb") as fh:
            data = fh.read()
        h.update(("%s %d\n" % (_rel(f), len(data))).encode())
        h.update(data)
    return h.hexdigest()


def embedded_digest(sopath):
    """The src_sha256 a built .so/.pyd carries, read from the file without
    loading it; None for a build that predates the embedded build info."""
    with open(sopath, "rb") as fh:
        m = re.search(b'"src_sha256": "([0-9a-f]{64})"', fh.read())
    return m.group(1).decode() if m else None


def embedded_git(sopath):
    """The "git" field a built .so/.pyd carries (None if it has none, or was
    built outside a git checkout)."""
    with open(sopath, "rb") as fh:
        m = re.search(b'"git": "([^"]*)"', fh.read())
    return m.group(1).decode() if m else None


def _git(*args):
    # Only ask git about REPO itself: in an unpacked sdist inside some other
    # checkout, git would silently walk up and describe THAT repository.
    try:
        with open(os.devnull, "w") as null:
            top = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--show-toplevel"],
                                          stderr=null).decode().strip()
            if os.path.realpath(top) != os.path.realpath(REPO):
                return None
            return subprocess.check_output(["git", "-C", REPO] + list(args),
                                           stderr=null).decode().strip()
    except Exception:  # no git, not a checkout, or "dubious ownership" in a container
        return None


def _compiler_id(cmd):
    try:
        out = subprocess.check_output([cmd, "--version"], stderr=subprocess.STDOUT)
        return out.decode("utf-8", "replace").splitlines()[0].strip()
    except Exception:
        return cmd


def git_state():
    """(describe, modified) of the compiled files: `git describe --tags
    --always`, with -dirty when a compiled file differs from that commit or
    is not yet tracked, and the list of those files.  (None, []) outside a
    git checkout."""
    # Only the files that go into the .so count: an edited notebook or test
    # does not make a build "dirty". Files inside a submodule (lz4, zstd, ...)
    # are covered by naming the submodule, which also catches a moved commit.
    subs = (_git("config", "--file", ".gitmodules", "--get-regexp", r"\.path$") or "").split()[1::2]
    paths = sorted(set(next((m for m in subs if r.startswith(m + "/")), r)
                       for r in map(_rel, _digest_files())))
    describe = _git("describe", "--tags", "--always")
    # status, not diff: a new, still untracked source or header is a change
    # too (diff HEAD does not list it).
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *paths)
    # "XY path" (or "R  old -> new"); _git() strips the output, which eats the
    # leading space of a first " M path", so split on whitespace rather than
    # slicing a fixed column.
    modified = sorted(set(line.split(None, 1)[1].split(" -> ")[-1]
                          for line in status.splitlines() if line.strip())) \
        if status else []
    if describe and modified:
        describe += "-dirty"
    return describe, modified


def build_info(compiler, plat):
    """The build description embedded in the .so (see bslz4_to_sparse.build_info())."""
    with open(os.path.join(REPO, "src", "__init__.py")) as f:
        version = re.search(r'^version = "([^"]+)"', f.read(), re.M).group(1)
    describe, modified = git_state()
    return {
        "version": version,
        # a tag when built clean on a tagged commit, else tag-N-gHASH; with
        # -dirty when a compiled file differs from that commit (listed)
        "git": describe,
        "modified": modified,
        "src_sha256": source_digest(),
        "compiler": compiler,
        "platform": plat,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


_BUILD_INFO_C = """\
/* Generated by tools/build_extension.py for one build; not kept in the repo. */
#include <string.h>

static const char bslz4_build_info_json[] = "%s";

int bslz4_build_info(char *out, int n) {
    int len = (int)sizeof(bslz4_build_info_json) - 1;
    if (n > 0)
        memcpy(out, bslz4_build_info_json, (size_t)(len < n ? len : n));
    return len;
}
"""


def _write_build_info_c(builddir, info):
    text = json.dumps(info, sort_keys=True, ensure_ascii=True)
    path = os.path.join(builddir, "bslz4_build_info.c")
    with open(path, "w") as f:
        f.write(_BUILD_INFO_C % text.replace("\\", "\\\\").replace('"', '\\"'))
    return path


# The C++ is template expansion only: no libstdc++ types, no new/delete, no
# exceptions, no RTTI.  The one hidden libstdc++ dependency is
# __cxa_guard_acquire/release, emitted for thread-safe function-local statics
# (the AVX2 lane table of the collect kernel), so turn that off too.  With these
# flags the .so needs only libc/libm and is linked with the C driver.
_CXX_FLAGS = ["-std=c++11", "-fno-threadsafe-statics", "-fno-exceptions", "-fno-rtti"]


# Code layout.  Unpinned, the speed of a hot loop moved with whatever was compiled or linked
# before it: one constant changed in the driver made LZ4_decompress_safe ~25 % slower
# (2026-10-04), and the mask change of 0.0.23 made the int64-to-float64 pass of csc-nosplit-int
# ~25 % slower (FAZIT, silicon; same instructions, another address).  So every function and loop
# starts on 64 bytes.  On x86 the branches also stay clear of 32-byte boundaries: Intel CPUs
# with the JCC erratum microcode (Skylake to Cascade Lake) lose the decoded copy of a jump that
# touches one.  Measured on one pinned core, two interleaved rounds, against plain -O2
# (2026-12-05): Xeon Gold 6248 real_data x1.07, kernels x1.08 (206 of 364 rows faster, 1 slower);
# EPYC 9654 x1.00 and x1.01.  Aligning without the branch rule cost the Xeon 2 to 5 %.
# BSLZ4_LAYOUT_CFLAGS replaces the probed flags (empty: none).
_ALIGN_FLAGS = ["-falign-functions=64", "-falign-loops=64"]
_BRANCH_FLAGS = (["-Wa,-mbranches-within-32B-boundaries"],   # gcc, binutils >= 2.34
                 ["-mbranches-within-32B-boundaries"])       # clang's integrated assembler


def _accepted(cc, flags, builddir):
    """True when cc compiles a one-line C file with these flags (an older assembler, or
    another target, refuses some)."""
    src = os.path.join(builddir, "layout_probe.c")
    with open(src, "w") as f:
        f.write("int bslz4_layout_probe(int x) { return x + 1; }\n")
    try:
        subprocess.check_output([cc] + flags + ["-c", src, "-o", src + ".o"],
                                stderr=subprocess.STDOUT)
        return True
    except (subprocess.CalledProcessError, OSError):
        return False


def _layout_flags(cc, plat, builddir):
    if "BSLZ4_LAYOUT_CFLAGS" in os.environ:
        return os.environ["BSLZ4_LAYOUT_CFLAGS"].split()
    if plat.startswith("darwin"):
        return []
    flags = list(_ALIGN_FLAGS) if _accepted(cc, _ALIGN_FLAGS, builddir) else []
    if re.search(r"(x86_64|amd64|i[3-6]86|x86)$", plat):
        for b in _BRANCH_FLAGS:
            if _accepted(cc, b, builddir):
                flags += b
                break
    return flags


def _build_gcc(srcs, incs, outpath, plat, builddir):
    """gcc- or clang-style driver (CC/CXX from the environment)."""
    cc = os.environ.get("CC") or "gcc"
    cxx = os.environ.get("CXX") or "g++"
    arch_flags = ["-maltivec", "-mvsx", "-DNO_WARN_X86_INTRINSICS"] if plat == "linux_ppc64le" else []
    win = plat.startswith("win")
    if win and "clang" not in _compiler_id(cc).lower():
        # gcc on Win64 assumes 32/64-byte stack alignment it never sets up
        # (GCC bug 54412): aligned AVX spills to the stack crash.  Have gas
        # emit the unaligned moves instead (binutils >= 2.38).  clang (and
        # zig) realign the stack themselves.
        arch_flags = ["-Wa,-muse-unaligned-vector-move"]
    layout = _layout_flags(cc, plat, builddir)
    print("code layout flags: %s" % (" ".join(layout) or "none"))
    objs = []
    for s in srcs:
        obj = os.path.join(builddir, os.path.basename(s) + ".o")
        cmd = [cc if s.endswith(".c") else cxx, "-O2", "-DZSTD_DISABLE_ASM"] + ([] if win else ["-fPIC"])
        cmd += ["-I%s" % i for i in incs]
        cmd += _CXX_FLAGS if s.endswith(".cpp") else []
        cmd += arch_flags
        cmd += layout
        cmd += os.environ.get("BSLZ4_EXTRA_CFLAGS", "").split()     # e.g. PGO
        cmd += ["-c", s, "-o", obj]
        subprocess.check_call(cmd)
        objs.append(obj)
    link = [cc, "-shared", "-o", outpath] + objs + ["-lm"]
    link += _export_flags(plat, builddir)
    link += os.environ.get("BSLZ4_EXTRA_LDFLAGS", "").split()
    if not plat.startswith("darwin"):
        link.append("-static-libgcc")
    subprocess.check_call(link)


# The only symbols the extension exports: the module init functions (Python 3
# and Python 2).  Everything else stays local to the .so, so the bundled lz4,
# zstd and bitshuffle (whose headers force default visibility) and our own C
# functions cannot collide with, or be interposed by, the same names in another
# loaded library.  Done at link time so the compiled code does not change.
# Windows needs nothing: only __declspec(dllexport) symbols are exported there,
# and only the init functions carry it (we never define LZ4_DLL_EXPORT or
# ZSTD_DLL_EXPORT).
_EXPORTS = ["PyInit__bslz4_to_sparse", "init_bslz4_to_sparse"]


def _export_flags(plat, builddir):
    if plat.startswith("win"):
        return []
    if plat.startswith("darwin"):
        return ["-Wl,-exported_symbol,_%s" % name for name in _EXPORTS]
    path = os.path.join(builddir, "exports.map")
    with open(path, "w") as f:
        f.write("{\n  global:\n%s  local: *;\n};\n"
                % "".join("    %s;\n" % name for name in _EXPORTS))
    return ["-Wl,--version-script=%s" % path]


def _build_msvc(srcs, incs, outpath, builddir):
    # Assumes the MSVC environment (vcvars) is set up by the caller. cl
    # compiles .c as C and .cpp as C++ and links in one /LD invocation.
    cl = os.environ.get("CC") or "cl"
    cmd = [cl, "/nologo", "/LD", "/O2", "/DZSTD_DISABLE_ASM", "/std:c++14",
           "/GR-", "/EHs-c-", "/Zc:threadSafeInit-"]
    cmd += ["/I%s" % i for i in incs]
    cmd += ["/Fe%s" % outpath, "/Fo%s\\" % builddir]     # objects in builddir, not the cwd
    cmd += srcs
    # the import library and .exp go to builddir, not next to the .pyd
    cmd += ["/link", "/IMPLIB:%s" % os.path.join(builddir, "_bslz4_to_sparse.lib")]
    subprocess.check_call(cmd)
    # cl honours /Fe, but if it still emitted a .dll, normalise to .pyd.
    if not os.path.exists(outpath):
        alt = os.path.splitext(outpath)[0] + ".dll"
        if os.path.exists(alt):
            os.rename(alt, outpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-platform", default=None,
                    help="platform key for the output filename (e.g. linux_aarch64); default host")
    ap.add_argument("--build-dir", default=None,
                    help="scratch dir for object files (default: build/build_extension); "
                         "use a distinct one per target when building several in one tree")
    ap.add_argument("--out", default=None,
                    help="output directory (default: the package source dir src/)")
    args = ap.parse_args()

    plat = args.target_platform or _platform_key()
    if args.target_platform:
        # _platform_key() uses the host; honour a cross target explicitly.
        pass
    is_windows = plat.startswith("win") or os.name == "nt"
    suffix = ".pyd" if is_windows else ".so"
    outdir = os.path.abspath(args.out or os.path.join(REPO, "src"))
    _makedirs(outdir)
    outname = "_bslz4_to_sparse.c2py23-%s%s" % (plat, suffix)
    outpath = os.path.join(outdir, outname)

    srcs = _sources()
    builddir_ = os.path.abspath(args.build_dir or os.path.join(REPO, "build", "build_extension"))
    _makedirs(builddir_)
    for lib, rel in _PATCHED:
        if _patch_files(lib):
            # the submodule stays at the upstream commit; our patches
            # (patches/<lib>) go into a copy compiled in its place
            orig = os.path.join(REPO, rel)
            patched = _apply_patches(orig, _patch_files(lib),
                                     os.path.join(builddir_, os.path.basename(rel)))
            srcs = [patched if s == orig else s for s in srcs]
    incs = _include_dirs()
    builddir = os.path.abspath(args.build_dir or os.path.join(REPO, "build", "build_extension"))
    _makedirs(builddir)

    if is_windows and os.environ.get("MSVC_ENV", "").lower() not in ("1", "true", "yes"):
        # Default to the mixer/gcc cross toolchain if one is provided.
        use_msvc = not os.environ.get("CC")
    else:
        use_msvc = sys.platform == "win32"
    cc = os.environ.get("CC") or ("cl" if use_msvc else "gcc")
    info = build_info(cc if use_msvc else _compiler_id(cc), plat)
    srcs.append(_write_build_info_c(builddir, info))
    print("build info: %s" % json.dumps(info, sort_keys=True))

    if use_msvc:
        _build_msvc(srcs, incs, outpath, builddir)
    else:
        _build_gcc(srcs, incs, outpath, plat, builddir)

    print("wrote %s" % outpath)


if __name__ == "__main__":
    main()

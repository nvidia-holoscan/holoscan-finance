# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GIL-free native drain, built on first use into a writable cache directory.

``load_daqiri_drain()`` compiles ``daqiri_drain.cpp`` against the installed DAQIRI (``DAQIRI_ROOT``, default ``/opt/daqiri``), the CUDA driver API
(linked against the stub; CuPy loads the driver) and pybind11, then imports it. The headers
must match ``_daqiri``'s pybind11 internals, so the system headers (apt ``pybind11-dev``)
come before a pip ``pybind11``: ``HOLOSCAN_FINANCE_PYBIND11_INCLUDE``, then ``/usr/include``,
then pip. The shared object goes to ``HOLOSCAN_FINANCE_NATIVE_CACHE``, else
``$CUPY_CACHE_DIR/native``, else ``~/.cache/holoscan-finance/native``; its key covers the
source, Python, compiler, flags, DAQIRI version, pybind11 internals and NumPy major, so an
image change never reuses a stale build. A cache directory or shared object that is not
private to this user (see ``_not_private``) is never loaded and its permissions are never
changed: such a shared object is replaced by a fresh build, and for such a directory (or one
that cannot be created or written) the drain is built into a private temporary directory for
this run (logged). It returns None (logged; the caller uses the Python drain) when the build
fails or ``HOLOSCAN_FINANCE_NATIVE=0`` or ``HOLOSCAN_FINANCE_NATIVE_DRAIN=0``. The sources
call it before ``daqiri_init``: the cold build takes about 5 s, which must not run with the
NIC up and unpolled.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import importlib.util
import logging
import os
import re
import stat
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from types import ModuleType

from ...marketdata.gpu_sbe import HEADER_COLS

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).with_name("daqiri_drain.cpp")
_SYSTEM_INCLUDE = Path("/usr/include")
_SWITCHES = ("HOLOSCAN_FINANCE_NATIVE", "HOLOSCAN_FINANCE_NATIVE_DRAIN")
_MODULE = "_daqiri_drain"


def _cache_dir() -> Path:
    explicit = os.environ.get("HOLOSCAN_FINANCE_NATIVE_CACHE")
    if explicit:
        return Path(explicit)
    cupy = os.environ.get("CUPY_CACHE_DIR")
    return Path(cupy) / "native" if cupy else Path.home() / ".cache/holoscan-finance/native"


def _not_private(path: Path, *, directory: bool) -> str | None:
    """Why a cache entry is not private to this user, or None if it is: a symlink, the wrong
    kind of file, an owner other than this user or root, or write access for group or
    others. The entry is executed in this process, and another local account may have
    planted or changed it; removing the write access afterwards would not undo that, so
    such an entry is never loaded and its permissions are left as they are."""
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        return "is a symlink"
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        return "is not a directory" if directory else "is not a regular file"
    if info.st_uid not in (os.geteuid(), 0):
        return f"is owned by uid {info.st_uid}"
    if info.st_mode & 0o022:
        return "is writable by group or others"
    return None


def _pybind11_include() -> Path:
    """The pybind11 headers to build with: the override, the system ones, else pip's."""
    explicit = os.environ.get("HOLOSCAN_FINANCE_PYBIND11_INCLUDE")
    if explicit:
        return Path(explicit)
    if (_SYSTEM_INCLUDE / "pybind11" / "pybind11.h").exists():
        return _SYSTEM_INCLUDE
    try:
        import pybind11
    except ImportError as exc:
        raise ImportError("pybind11 headers not found (install pybind11-dev)") from exc
    return Path(pybind11.get_include())


def _pybind11_version(include: Path) -> str:
    """``major.minor.patch`` of the headers in ``include`` ("" if unreadable)."""
    try:
        text = (include / "pybind11" / "detail" / "common.h").read_text()
    except OSError:
        return ""
    parts = [
        re.search(rf"#define PYBIND11_VERSION_{part}\s+(\S+)", text)
        for part in ("MAJOR", "MINOR", "PATCH")
    ]
    return ".".join(m.group(1) for m in parts if m)


def _internals_id(daqiri: ModuleType) -> str:
    """The pybind11 internals id compiled into DAQIRI's extension (``__pybind11_internals_v5_…``):
    the drain must be built against the same internals to accept DAQIRI's types."""
    path = getattr(getattr(daqiri, "_daqiri", None), "__file__", None)
    if not path:
        return ""
    found = re.search(rb"__pybind11_internals_v\w+__", Path(path).read_bytes())
    return found.group().decode() if found else ""


def _cache_key(compiler: str, include: Path, flags: list[str]) -> str:
    import daqiri
    import numpy

    parts = (
        _SOURCE.read_bytes(),
        sys.version.encode(),
        compiler.encode(),
        " ".join(flags).encode(),
        getattr(daqiri, "__version__", "").encode(),
        _internals_id(daqiri).encode(),
        f"{include}:{_pybind11_version(include)}".encode(),
        numpy.__version__.split(".")[0].encode(),
    )
    return hashlib.sha256(b"\0".join(parts)).hexdigest()[:16]


def _compile(cxx: str, flags: list[str], output: Path) -> Path:
    """Build the drain at ``output``, in a directory this process has just created for itself
    (mode 0700): nothing can have been planted at that name and no other account can open the
    file while it is written. Whatever the umask, it ends without write access for group or
    others."""
    cmd = [cxx, "-O2", "-shared", "-fPIC", "-std=c++17", str(_SOURCE), "-o", str(output), *flags]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    os.chmod(output, stat.S_IMODE(os.stat(output).st_mode) & ~0o022)
    return output


def _cached(name: str, cxx: str, flags: list[str]) -> Path:
    """The build in the cache directory, compiled on first use. A build found there that is
    not private (it may not be ours) is replaced, not trusted. OSError if the directory cannot
    be used: it is not private to this user, or it cannot be created or written."""
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    reason = _not_private(cache, directory=True)
    if reason is not None:
        raise PermissionError(f"directory {cache} {reason}")
    target = cache / name
    if os.path.lexists(target):
        reason = _not_private(target, directory=False)
        if reason is None:
            return target
        logger.warning("native cache file %s %s: rebuilding it", target, reason)
    with tempfile.TemporaryDirectory(
        dir=cache, prefix=".build-", ignore_cleanup_errors=True
    ) as scratch:
        # Atomic: concurrent builders never load a partial file. A symlink is not followed.
        os.replace(_compile(cxx, flags, Path(scratch) / name), target)
    return target


def _load(target: Path) -> type:
    """Import the shared object and return its ``Drain``."""
    loader = importlib.machinery.ExtensionFileLoader(_MODULE, str(target))
    spec = importlib.util.spec_from_file_location(_MODULE, str(target), loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    if module.HEADER_COLS != HEADER_COLS:  # the ring's header rows are copied by width
        raise ImportError(
            f"native drain writes {module.HEADER_COLS} header columns, gpu_sbe {HEADER_COLS}"
        )
    return module.Drain


def _build() -> type:
    """Compile into the cache (once per key) and import the module's ``Drain``."""
    root = Path(os.environ.get("DAQIRI_ROOT", "/opt/daqiri"))
    cuda = Path(os.environ.get("CUDA_PATH", "/usr/local/cuda"))
    cxx = os.environ.get("CXX", "c++")
    include = _pybind11_include()
    flags = [
        f"-I{sysconfig.get_paths()['include']}", f"-I{include}",
        f"-I{root / 'include'}", f"-I{cuda / 'include'}",
        f"-L{root / 'lib'}", "-ldaqiri", f"-Wl,-rpath,{root / 'lib'}",
        f"-L{cuda / 'lib64' / 'stubs'}", "-lcuda",  # link-time only: CuPy loads the driver
    ]  # fmt: skip
    compiler = subprocess.run([cxx, "--version"], capture_output=True, text=True, check=True)
    key = _cache_key(compiler.stdout, include, flags)
    name = f"{_MODULE}_{key}{sysconfig.get_config_var('EXT_SUFFIX')}"
    target = None
    try:
        target = _cached(name, cxx, flags)
    except OSError as exc:
        # The cache only saves the build time. One that is not private is not ours to repair
        # (it may be shared on purpose) and its contents are not trusted, so nothing in it is
        # loaded or changed; the drain is built for this run instead.
        logger.warning(
            "native cache not used (%s): building the drain into a private temporary "
            "directory for this run; a cache directory private to this user keeps the build",
            exc,
        )
    if target is not None:
        return _load(target)
    with tempfile.TemporaryDirectory(
        prefix="holoscan-finance-native-", ignore_cleanup_errors=True
    ) as scratch:
        return _load(_compile(cxx, flags, Path(scratch) / name))  # stays mapped once loaded


@functools.cache
def load_daqiri_drain() -> type | None:
    """The native ``Drain`` class, or None (logged) if disabled or the build fails.

    Built once per process, cached on disk across processes (if the cache directory can be
    used: see ``_cached``)."""
    for var in _SWITCHES:  # ablation and troubleshooting
        if os.environ.get(var, "1") == "0":
            logger.info("native daqiri_drain disabled by %s=0", var)
            return None
    try:
        return _build()
    except (OSError, subprocess.CalledProcessError, ImportError) as exc:
        logger.warning("native daqiri_drain unavailable: %s", getattr(exc, "stderr", "") or exc)
        return None


__all__ = ["load_daqiri_drain"]

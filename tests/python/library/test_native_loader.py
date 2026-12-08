# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``load_daqiri_drain`` with the compiler mocked: the pybind11 include order (override,
system, pip), the cache key (an image change never reuses a stale build), the switches and
the cache's privacy (a directory or build another account could change is never loaded).
No DAQIRI and no compiler needed; the real build runs in the DAQIRI image."""

from __future__ import annotations

import logging
import os
import stat
import subprocess
import sys
import sysconfig
import types
from pathlib import Path

import numpy
import pytest

from holoscan_finance.ingest import native


class Compiler:
    """``subprocess.run`` for the loader: answers ``--version`` and "compiles" a file that is
    not a shared object, so the import that follows fails like a broken build."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        self.commands.append(list(cmd))
        if "--version" not in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_text("not an ELF file")
        return subprocess.CompletedProcess(cmd, 0, stdout="c++ (fake) 13.3\n", stderr="")

    @property
    def builds(self) -> list[list[str]]:
        return [c for c in self.commands if "--version" not in c]


def headers(root: Path, version: str = "2.11.1") -> Path:
    major, minor, patch = version.split(".")
    (root / "pybind11" / "detail").mkdir(parents=True)
    (root / "pybind11" / "pybind11.h").write_text("")
    (root / "pybind11" / "detail" / "common.h").write_text(
        f"#define PYBIND11_VERSION_MAJOR {major}\n#define PYBIND11_VERSION_MINOR {minor}\n"
        f"#define PYBIND11_VERSION_PATCH {patch}\n"
    )
    return root


@pytest.fixture
def compiler(monkeypatch, tmp_path):
    """A clean loader: no switches, an empty system include, no pip pybind11, a fake
    ``daqiri`` and a private cache directory."""
    for var in native._SWITCHES + ("HOLOSCAN_FINANCE_PYBIND11_INCLUDE",):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOLOSCAN_FINANCE_NATIVE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(native, "_SYSTEM_INCLUDE", tmp_path / "usr-include")
    monkeypatch.setitem(sys.modules, "pybind11", None)
    monkeypatch.setitem(sys.modules, "daqiri", types.SimpleNamespace(__version__="2026.7.0"))
    fake = Compiler()
    monkeypatch.setattr(native.subprocess, "run", fake)
    native.load_daqiri_drain.cache_clear()
    yield fake
    native.load_daqiri_drain.cache_clear()


def include_of(command: list[str]) -> str:
    """The pybind11 ``-I`` (the second one; the first is Python's)."""
    includes = [c[2:] for c in command if c.startswith("-I")]
    assert includes[0] == sysconfig.get_paths()["include"]
    return includes[1]


def test_system_pybind11_comes_before_pip(compiler, monkeypatch, tmp_path):
    pip = headers(tmp_path / "pip")
    monkeypatch.setitem(
        sys.modules, "pybind11", types.SimpleNamespace(get_include=lambda: str(pip))
    )
    assert native.load_daqiri_drain() is None  # the fake build does not import
    assert include_of(compiler.builds[-1]) == str(pip)

    native.load_daqiri_drain.cache_clear()
    system = headers(tmp_path / "usr-include")
    native.load_daqiri_drain()
    assert include_of(compiler.builds[-1]) == str(system)

    native.load_daqiri_drain.cache_clear()
    monkeypatch.setenv("HOLOSCAN_FINANCE_PYBIND11_INCLUDE", str(tmp_path / "override"))
    native.load_daqiri_drain()
    assert include_of(compiler.builds[-1]) == str(tmp_path / "override")


def test_no_pybind11_headers_is_a_logged_none(compiler, caplog):
    with caplog.at_level(logging.WARNING, logger=native.__name__):
        assert native.load_daqiri_drain() is None
    assert compiler.builds == [] and "pybind11 headers not found" in caplog.text


def test_build_command_target_and_cache_hit(compiler, monkeypatch, tmp_path):
    headers(tmp_path / "usr-include")
    monkeypatch.setenv("DAQIRI_ROOT", "/opt/daqiri")
    monkeypatch.setenv("CUDA_PATH", "/usr/local/cuda")
    assert native.load_daqiri_drain() is None
    assert native.load_daqiri_drain() is None  # once per process
    (cmd,) = compiler.builds
    assert cmd[cmd.index("-o") - 1] == str(native._SOURCE)
    assert {"-shared", "-fPIC", "-std=c++17", "-ldaqiri", "-lcuda"} <= set(cmd)
    assert "-L/usr/local/cuda/lib64/stubs" in cmd  # link-time only: CuPy loads the driver
    assert "-I/opt/daqiri/include" in cmd and "-Wl,-rpath,/opt/daqiri/lib" in cmd
    (built,) = (tmp_path / "cache").iterdir()
    assert built.name.startswith("_daqiri_drain_")
    assert built.name.endswith(sysconfig.get_config_var("EXT_SUFFIX"))

    native.load_daqiri_drain.cache_clear()
    native.load_daqiri_drain()  # a new process: the cached file is reused
    assert len(compiler.builds) == 1


def test_cache_key_covers_the_image(compiler, monkeypatch, tmp_path):
    include = headers(tmp_path / "usr-include")

    def key(compiler: str = "c++ 13.3", include: Path = include, flags=("-lcuda",)) -> str:
        return native._cache_key(compiler, include, list(flags))

    base = key()
    assert key() == base
    assert key(compiler="c++ 14.1") != base
    assert key(flags=("-lcuda", "-O3")) != base
    newer = headers(tmp_path / "newer", version="3.0.1")
    assert native._pybind11_version(newer) == "3.0.1"
    assert key(include=newer) != base

    monkeypatch.setitem(sys.modules, "daqiri", types.SimpleNamespace(__version__="2026.8.0"))
    assert key() != base
    monkeypatch.setitem(sys.modules, "daqiri", types.SimpleNamespace(__version__="2026.7.0"))
    assert key() == base

    numpy_version = numpy.__version__
    monkeypatch.setattr(numpy, "__version__", "3.0.0")
    assert key() != base
    monkeypatch.setattr(numpy, "__version__", numpy_version)

    # The internals compiled into _daqiri: the drain must share them to take DAQIRI's types.
    extension = tmp_path / "_daqiri.so"
    extension.write_bytes(
        b"\0ELF...\0__pybind11_internals_v11_system_libstdcpp_gxx_abi_1xxx__\0..."
    )
    daqiri = types.SimpleNamespace(
        __version__="2026.7.0", _daqiri=types.SimpleNamespace(__file__=str(extension))
    )
    monkeypatch.setitem(sys.modules, "daqiri", daqiri)
    assert (
        native._internals_id(daqiri) == "__pybind11_internals_v11_system_libstdcpp_gxx_abi_1xxx__"
    )
    assert key() != base


@pytest.mark.parametrize("switch", ["HOLOSCAN_FINANCE_NATIVE", "HOLOSCAN_FINANCE_NATIVE_DRAIN"])
def test_switches_disable_the_build(compiler, monkeypatch, tmp_path, switch):
    headers(tmp_path / "usr-include")
    monkeypatch.setenv(switch, "0")
    assert native.load_daqiri_drain() is None
    assert compiler.commands == []


def test_a_failed_compile_is_a_logged_none(compiler, monkeypatch, tmp_path, caplog):
    headers(tmp_path / "usr-include")

    def broken(cmd, **kwargs):
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="c++\n", stderr="")
        raise subprocess.CalledProcessError(1, cmd, stderr="daqiri/common.h: No such file")

    monkeypatch.setattr(native.subprocess, "run", broken)
    with caplog.at_level(logging.WARNING, logger=native.__name__):
        assert native.load_daqiri_drain() is None
    assert "daqiri/common.h: No such file" in caplog.text
    assert not list((tmp_path / "cache").glob("*.so"))


OTHER_UID = os.geteuid() + 1  # neither this user nor root


def owned_by_another_user(monkeypatch, path: Path) -> None:
    """``os.lstat`` reports ``path`` as owned by ``OTHER_UID``. Root can run these tests
    too; a real chown would need privileges."""
    real = os.lstat

    def lstat(target, *args, **kwargs):
        info = real(target, *args, **kwargs)
        if os.fspath(target) != str(path):
            return info
        fields = list(info)
        fields[stat.ST_UID] = OTHER_UID
        return os.stat_result(fields)

    monkeypatch.setattr(native.os, "lstat", lstat)


def output_of(command: list[str]) -> Path:
    return Path(command[command.index("-o") + 1])


@pytest.fixture
def loaded(monkeypatch):
    """``_load`` replaced by a record of each file it was given and that file's contents at
    the time (the fake build cannot be imported)."""
    seen = []
    monkeypatch.setattr(native, "_load", lambda target: seen.append((target, target.read_text())))
    return seen


def test_a_new_cache_directory_and_build_are_private_whatever_the_umask(
    compiler, monkeypatch, tmp_path
):
    """The compiler writes into a fresh 0700 directory inside the cache: nothing can have been
    planted at its output name and no other account can open the file while it is written."""
    headers(tmp_path / "usr-include")
    modes = []

    def run(cmd, **kwargs):
        if "-o" in cmd:
            modes.append(stat.S_IMODE(output_of(cmd).parent.stat().st_mode))
        return compiler(cmd, **kwargs)

    monkeypatch.setattr(native.subprocess, "run", run)
    previous = os.umask(0)  # leaves the compiler's output writable by everyone
    try:
        native.load_daqiri_drain()
    finally:
        os.umask(previous)
    cache = tmp_path / "cache"
    (built,) = cache.iterdir()
    assert cache.stat().st_mode & 0o077 == 0 and not built.stat().st_mode & 0o022
    scratch = output_of(compiler.builds[-1]).parent
    assert scratch.parent == cache and modes == [0o700] and not scratch.exists()

    native.load_daqiri_drain.cache_clear()
    native.load_daqiri_drain()  # so that build is trusted: no second compile
    assert len(compiler.builds) == 1


PROBLEMS = {
    "writable": "is writable by group or others",
    "foreign": f"is owned by uid {OTHER_UID}",
    "symlink": "is a symlink",
}


@pytest.mark.parametrize("problem", PROBLEMS)
def test_a_cached_build_that_is_not_private_is_replaced_not_loaded(
    compiler, loaded, monkeypatch, tmp_path, caplog, problem
):
    """Removing the write access would not undo a change another account already made."""
    headers(tmp_path / "usr-include")
    cache = tmp_path / "cache"
    native.load_daqiri_drain()
    (built,) = cache.iterdir()
    elsewhere = tmp_path / "elsewhere.so"
    if problem == "writable":
        built.chmod(0o666)
        built.write_text("changed by another account")
    elif problem == "foreign":
        built.write_text("planted by another account")
        owned_by_another_user(monkeypatch, built)
    else:
        built.unlink()
        elsewhere.write_text("planted by another account")
        built.symlink_to(elsewhere)
    native.load_daqiri_drain.cache_clear()
    with caplog.at_level(logging.WARNING, logger=native.__name__):
        native.load_daqiri_drain()
    assert f"{built} {PROBLEMS[problem]}: rebuilding it" in caplog.text
    assert len(compiler.builds) == 2 and "not used" not in caplog.text
    assert loaded == [(built, "not an ELF file")] * 2  # never the other account's bytes
    assert [p.name for p in cache.iterdir()] == [built.name]
    assert not built.is_symlink() and not built.stat().st_mode & 0o022
    if problem == "symlink":
        assert elsewhere.read_text() == "planted by another account"  # not written through


def built_for_this_run(loaded) -> bool:
    """The last load was our build, from a temporary directory that is gone again."""
    target, text = loaded[-1]
    return (
        text == "not an ELF file"
        and target.parent.name.startswith("holoscan-finance-native-")
        and not target.parent.exists()
    )


@pytest.mark.parametrize("problem", PROBLEMS)
def test_a_cache_directory_that_is_not_private_is_left_alone_and_not_used(
    compiler, loaded, monkeypatch, tmp_path, caplog, problem
):
    """It may be shared on purpose (``/tmp``, a team's directory), so its permissions stay;
    the drain is built into a temporary directory instead and still loaded."""
    headers(tmp_path / "usr-include")
    cache = tmp_path / "cache"
    native.load_daqiri_drain()
    (built,) = cache.iterdir()
    built.write_text("planted by another account")
    if problem == "writable":
        cache.chmod(0o1777)
    elif problem == "foreign":
        owned_by_another_user(monkeypatch, cache)
    else:
        cache.rename(tmp_path / "real")
        cache.symlink_to(tmp_path / "real", target_is_directory=True)
    mode = cache.stat().st_mode
    native.load_daqiri_drain.cache_clear()
    with caplog.at_level(logging.WARNING, logger=native.__name__):
        native.load_daqiri_drain()
    assert f"native cache not used (directory {cache} {PROBLEMS[problem]})" in caplog.text
    assert len(compiler.builds) == 2 and built_for_this_run(loaded)
    assert cache.stat().st_mode == mode and [p.name for p in cache.iterdir()] == [built.name]
    assert built.read_text() == "planted by another account"


@pytest.mark.parametrize(
    "obstacle",
    [
        "file-at-cache-path",
        "directory-at-build-name",
        pytest.param(
            "read-only",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere"),
        ),
    ],
)
def test_a_cache_that_cannot_be_written_does_not_disable_the_native_drain(
    compiler, loaded, tmp_path, caplog, obstacle
):
    """Such as root's cache directory for another user: the drain is built for this run."""
    headers(tmp_path / "usr-include")
    cache = tmp_path / "cache"
    if obstacle == "file-at-cache-path":
        cache.write_text("")
    elif obstacle == "directory-at-build-name":
        native.load_daqiri_drain()
        (built,) = cache.iterdir()
        built.unlink()
        built.mkdir()
        native.load_daqiri_drain.cache_clear()
    else:
        cache.mkdir(mode=0o500)
    try:
        with caplog.at_level(logging.WARNING, logger=native.__name__):
            native.load_daqiri_drain()
    finally:
        if obstacle == "read-only":
            cache.chmod(0o700)
    assert "native cache not used" in caplog.text and built_for_this_run(loaded)
    if obstacle == "directory-at-build-name":
        assert [p for p in cache.iterdir()] == [built] and built.is_dir()
    else:
        assert cache.is_file() or not list(cache.iterdir())


@pytest.mark.parametrize("shared", [False, True])
def test_a_failed_compile_is_tried_once_and_leaves_nothing_behind(
    compiler, monkeypatch, tmp_path, caplog, shared
):
    headers(tmp_path / "usr-include")
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    if shared:
        cache.chmod(0o1777)
    attempts = []

    def broken(cmd, **kwargs):
        if "--version" in cmd:
            return compiler(cmd, **kwargs)
        attempts.append(output_of(cmd))
        raise subprocess.CalledProcessError(1, cmd, stderr="daqiri/common.h: No such file")

    monkeypatch.setattr(native.subprocess, "run", broken)
    with caplog.at_level(logging.WARNING, logger=native.__name__):
        assert native.load_daqiri_drain() is None
    assert "daqiri/common.h: No such file" in caplog.text
    (output,) = attempts  # a compiler error is not tried again in the temporary directory
    assert not output.parent.exists() and not list(cache.iterdir())
    assert ("native cache not used" in caplog.text) == shared


def test_a_build_for_this_run_that_does_not_import_is_a_logged_none(compiler, tmp_path, caplog):
    headers(tmp_path / "usr-include")
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(0o1777)
    with caplog.at_level(logging.WARNING, logger=native.__name__):
        assert native.load_daqiri_drain() is None  # the fake build is not a shared object
    assert "native cache not used" in caplog.text
    assert "native daqiri_drain unavailable" in caplog.text
    assert not output_of(compiler.builds[-1]).parent.exists() and not list(cache.iterdir())

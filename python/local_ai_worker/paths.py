"""Resolve managed artifact paths and publish complete directories on Linux."""

import ctypes
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_MAX_JSON_BYTES = 1 << 20


def workspace_path(workspace: Path, value: object, *, must_exist: bool = True) -> Path:
    if not isinstance(value, str) or len(value) > 1024 or any(ord(char) < 32 for char in value):
        raise ValueError("artifact path must be a project-relative string")
    parts = value.split("/")
    if any(part in {"", ".", ".."} or "\\" in part for part in parts):
        raise ValueError("artifact path must be a project-relative path without traversal")
    current = workspace
    for index, part in enumerate(parts):
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            if must_exist:
                raise
            continue
        if stat.S_ISLNK(mode):
            raise ValueError(f"symbolic links are forbidden in artifact paths: {value}")
        if index < len(parts) - 1 and not stat.S_ISDIR(mode):
            raise ValueError(f"artifact path has a component that is not a directory: {value}")
    return current


def file_path(directory: Path, name: str) -> Path:
    path = workspace_path(directory, name)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"artifact file is not a regular file: {name}")
    return path


def read_json(path: Path) -> object:
    with path.open("rb") as stream:
        encoded = stream.read(_MAX_JSON_BYTES + 1)
    if len(encoded) > _MAX_JSON_BYTES:
        raise ValueError(f"JSON document is too large: {path.name}")
    return json.loads(encoded, parse_constant=_invalid_constant)


def _invalid_constant(constant: str) -> None:
    raise ValueError(f"non-finite JSON number: {constant}")


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _rename_new(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    at_fdcwd, rename_noreplace = -100, 1
    if renameat2(
        at_fdcwd,
        os.fsencode(source),
        at_fdcwd,
        os.fsencode(destination),
        rename_noreplace,
    ):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), destination)


def _create_durable_parents(directory: Path) -> None:
    missing = []
    current = directory
    while not current.exists():
        missing.append(current)
        current = current.parent
    for parent in reversed(missing):
        parent.mkdir(exist_ok=True)
        sync_directory(parent.parent)


@contextmanager
def atomic_directory(path: Path) -> Iterator[Path]:
    """Stage a new artifact on the same filesystem and publish it without overwriting."""
    if os.path.lexists(path):
        raise FileExistsError(f"artifact already exists: {path.name}")
    _create_durable_parents(path.parent)
    staged = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        yield staged
        for directory, _, filenames in os.walk(staged, topdown=False):
            for filename in filenames:
                with file_path(Path(directory), filename).open("rb") as stream:
                    os.fsync(stream.fileno())
            sync_directory(Path(directory))
        _rename_new(staged, path)
        sync_directory(path.parent)
    finally:
        if staged.exists():
            shutil.rmtree(staged)

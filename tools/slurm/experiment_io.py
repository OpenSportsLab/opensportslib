"""Small, dependency-free primitives shared by experiment adapters and Slurm."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def implementation_identity():
    paths = []
    for directory in (ROOT / "opensportslib", ROOT / "tools"):
        paths.extend(directory.rglob("*.py"))
        paths.extend(directory.rglob("*.sh"))
    return {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}


@contextmanager
def locked(path, *, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def adapter(name):
    """Campaigns reference trusted, importable local adapter classes."""
    module, symbol = name.rsplit(":", 1)
    return getattr(importlib.import_module(module), symbol)()


def config_document(path):
    # Imports the config subsystem only on compute nodes, never during submission.
    from opensportslib.core.config.editable import Config
    return Config.from_file(path).get_config()


def split_specs(document):
    yield from document["DATA"]["common"]["splits"].values()
    auxiliary = document["TRAIN"].get("sampling", {}).get("auxiliary", {})
    yield from auxiliary.get("splits", {}).values()


def master_path(data_root, logical):
    path = Path(logical)
    if path.is_absolute() or not path.parts or path.parts[0] != "data" or ".." in path.parts:
        raise ValueError(f"Dataset paths must be relative below data/: {logical}")
    return Path(data_root).joinpath(*path.parts[1:])


def required_files(document, data_root):
    """Map logical paths to physical files, rejecting external/symlink escapes."""
    files = {}
    for spec in split_specs(document):
        logical = Path(spec["annotation_path"])
        manifest = master_path(data_root, logical)
        files[str(logical)] = manifest
        for row in read_json(manifest)["data"]:
            for item in row["inputs"]:
                if not item.get("path"):
                    continue
                path = Path(spec["source_path"]) / item["path"]
                files[str(path)] = master_path(data_root, path)
    root = Path(data_root).resolve()
    for path in files.values():
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Dataset file escapes master data directory: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
    return files

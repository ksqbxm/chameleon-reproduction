"""Standard-library I/O shared by the login-node matrix driver and the container."""
import hashlib
import json
from pathlib import Path

from .process_control import write_json_atomic


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def external(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("output must resolve to an absolute directory outside the repository")
    return path.resolve()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, data)

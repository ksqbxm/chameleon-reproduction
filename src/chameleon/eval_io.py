"""Standard-library I/O shared by the login-node matrix driver and the container."""
import hashlib
import json
from pathlib import Path

from .process_control import write_json_atomic

KEYS = ("tokens", "labels", "loss_mask", "position_ids")
SHARED_KEYS = (*KEYS, "sample_ids")
SHARED_METADATA = ("samples.json", "effective.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_cache(root):
    return read_verified_cache(root)[1]


def read_verified_cache(root):
    manifest = (root / "cache.json").read_bytes()
    info = json.loads(manifest)
    hashes = info.get("files", {})
    shared = info.get("reference_contract", {}).get("measurement_semantics") == "atomic256"
    mismatches = []
    for key in SHARED_KEYS if shared else KEYS:
        if file_hash(root / (key + ".npy")) != hashes.get(key):
            mismatches.append(key)
    if shared:
        for name in SHARED_METADATA:
            if file_hash(root / name) != info.get("metadata_sha256", {}).get(name):
                mismatches.append(name)
    if mismatches:
        raise ValueError("\n".join(f"{key} cache file hash mismatch on {root}" for key in mismatches))
    return info, hashlib.sha256(manifest).hexdigest()


def external(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("output must resolve to an absolute directory outside the repository")
    return path.resolve()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, data)

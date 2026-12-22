"""Read-only 14B inputs. Safe to import on the login node without torch/numpy."""
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def verify_cache(cfg):
    root = Path(cfg["cache"])
    columns = ("tokens", "labels", "loss_mask", "position_ids", "sample_ids")
    names = {k + ".npy" for k in columns} | {
        "cache.json", "effective.json", "manifest.json", "t0_diff.json", "samples.json"}
    errors = []
    for name in sorted(names | {"SHA256SUMS"}):
        path = root / name
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing or symlink: {path}")
    if errors:
        raise ValueError("\n".join(errors))
    manifest = root / "SHA256SUMS"
    if sha(manifest) != cfg["sums_sha256"]:
        raise ValueError(f"unexpected checksum manifest: {manifest}")
    sums = {name: value for value, name in (line.split() for line in manifest.read_text().splitlines())}
    if set(sums) != names or sums["cache.json"] != cfg["cache_sha256"]:
        raise ValueError("incorrect shared cache manifest or cache.json identity")
    for name in sorted(names):
        if sha(root / name) != sums[name]:
            errors.append(f"checksum mismatch: {root / name}")
    if errors:
        raise ValueError("\n".join(errors))
    meta = json.loads((root / "cache.json").read_bytes())
    # The cache was exported once with the 14B tokenizer contract for every size.
    expected = dict(model_name="14b", seed=cfg["seed"], gbs=128,
                    padded_vocab_size=cfg["vocab_size"], split="98,1,1")
    if (any(meta["reference_contract"].get(k) != v for k, v in expected.items())
            or meta["count"] != cfg["sample_cycle"] or meta["seq"] != cfg["sequence_length"]
            or len(meta["batch_sha256"]) * 128 != meta["count"]
            or meta["files"] != {k: sums[k + ".npy"] for k in columns}):
        raise ValueError("incompatible 14B sample contract")
    return dict(cache_sha256=cfg["cache_sha256"], sums_sha256=cfg["sums_sha256"],
                count=meta["count"], batch_sha256=meta["batch_sha256"])


def verify_arrays(cfg):
    import numpy as np
    root = Path(cfg["cache"])
    n = cfg["sample_cycle"]
    if sha(root / "cache.json") != cfg["cache_sha256"]:
        raise ValueError("shared cache changed since preflight")
    for name in ("tokens", "labels", "loss_mask", "position_ids", "sample_ids"):
        a = np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        shape = (n,) if name == "sample_ids" else (n, cfg["sequence_length"])
        if a.shape != shape or a.dtype != ("<f4" if name == "loss_mask" else "<i8"):
            raise ValueError(f"invalid shared sample array {name}")
        if name == "sample_ids" and not np.array_equal(a, np.arange(n)):
            raise ValueError("invalid sample ID order")


def verify_batch(batch, step, gbs, hashes):
    if len(batch) != gbs or step < 1 or gbs <= 0 or gbs % 128 or not hashes:
        raise ValueError(f"incomplete shared batch at step {step}")
    for i in range(0, gbs, 128):
        block = ((step - 1) * (gbs // 128) + i // 128) % len(hashes)
        part = batch[i:i+128]
        if ([r[0] for r in part] != list(range(block * 128, (block + 1) * 128))
                or digest(part) != hashes[block]):
            raise ValueError(f"shared sample mismatch at step {step}, offset {i}")
    return digest(batch)

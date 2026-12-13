"""Export the reference GPTDataset in its native environment and read immutable rows."""
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


from .eval_io import external, file_hash, read, save


KEYS = ("tokens", "labels", "loss_mask", "position_ids")


def verify_cache(root):
    manifest = (root / "cache.json").read_bytes()
    info = json.loads(manifest)
    hashes = info["files"]
    shared = info.get("reference_contract", {}).get("measurement_semantics") == "atomic256"
    for key in (*KEYS, "sample_ids") if shared else KEYS:
        if file_hash(root / (key + ".npy")) != hashes[key]:
            raise ValueError(f"{key} cache file hash mismatch on {root}")
    if shared:
        for name in ("samples.json", "effective.json"):
            if file_hash(root / name) != info["metadata_sha256"][name]:
                raise ValueError(f"{name} cache file hash mismatch on {root}")
    return hashlib.sha256(manifest).hexdigest()


def check_shared_inputs(root, spec, cache):
    """Check the exported options against SOFT fa70f212, independent of its checkout."""
    samples, options = read(root/"samples.json"), read(root/"effective.json")
    c = spec["contract"]
    count = c["dataset_iters"] * c["gbs"]
    files = cache["files"]
    if (cache["count"] != count or cache["per_token"] or cache.get("loss_scale") not in (None,1.)
            or samples["input_sha256"] != cache["evidence_identity"]["input_sha256"]
            or any(samples[k] != c[k] for k in ("seq_length","seed","split")) or samples["eod_mask_loss"]
            or options["sample_arrays_sha256"] != files):
        raise ValueError("shared sample metadata differs from 8B contract")
    for key in (*KEYS, "sample_ids"):
        if samples["arrays"][key] != dict(file=key+".npy",sha256=files[key]):
            raise ValueError(f"inconsistent shared array metadata: {key}")
    ids = np.load(root/"sample_ids.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(ids, np.arange(count)) or any(
            v.shape != (count,c["seq_length"]) for v in arrays(str(root)).values()):
        raise ValueError("invalid shared sample order or array shape")
    expected = dict(adam_beta1=.9, adam_beta2=.999, adam_eps=1e-8, weight_decay=.01, lr=1e-5,
                    min_lr=1e-6, lr_decay_style="cosine", lr_warmup_iters=0, lr_decay_iters=18,
                    clip_grad=1., init_method_std=.02, reset_position_ids=False, reset_attention_mask=False,
                    eod_mask_loss=False, calculate_per_token_loss=False, decoupled_weight_decay=True,
                    apply_wd_to_qk_layernorm=False, scaled_init=True, main_params_dtype="fp32",
                    main_grads_dtype="fp32", exp_avg_dtype="fp32", exp_avg_sq_dtype="fp32")
    for k,v in expected.items():
        if options.get(k) != v:
            raise ValueError(f"unsupported shared training option {k}")
    for k,v in dict(optimizer="adam", use_distributed_optimizer=False,
                    **{k:expected[k] for k in ("lr","min_lr","lr_decay_style","lr_warmup_iters",
                        "adam_beta1","adam_beta2","adam_eps","weight_decay","clip_grad")}).items():
        if cache["optimizer"].get(k) != v:
            raise ValueError(f"unsupported cached optimizer option {k}")


def write_cache(dataset, count, seq, root):
    root.mkdir(parents=True, exist_ok=True)
    anchors, arrays = {}, {}
    for i in range(count):
        item = dataset[i]
        digest = hashlib.sha256()
        for k in KEYS:
            v = np.asarray(item[k])
            if v.shape != (seq,) or (k == "loss_mask" and not np.isin(v, (0, 1)).all()):
                raise ValueError(f"invalid {k} for sample {i}")
            if k == "position_ids" and not np.array_equal(v, np.arange(seq)):
                raise ValueError("reset position IDs are outside this workload")
            if not i:
                arrays[k] = np.lib.format.open_memmap(root / (k+".npy"), mode="w+", dtype=v.dtype, shape=(count,seq))
            if v.dtype != arrays[k].dtype:
                raise ValueError("sample dtype changed")
            arrays[k][i] = v
            if i < 8 and k != "position_ids":
                digest.update(v.tobytes())
        if i < 8:
            anchors[str(i)] = digest.hexdigest()
    for array in arrays.values():
        array.flush()
    return anchors, {k: file_hash(root/(k+".npy")) for k in KEYS}


@lru_cache(maxsize=2)
def arrays(root):
    return {key:np.load(Path(root)/(key+".npy"), mmap_mode="r", allow_pickle=False) for key in KEYS}


@dataclass
class CachedBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor
    witnesses: list

    def loss(self, logits, config):
        losses = F.cross_entropy(logits.float().transpose(1,2), self.targets, reduction="none") * self.mask
        return losses.sum() if config.per_token else (losses.sum(1)/self.mask.sum(1).clamp_min(1)).sum()


def effective_count(root, ids):
    return int(arrays(root)["loss_mask"][list(ids)].sum(dtype=np.int64))


def cache_batch(root, ids, device):
    a = arrays(root)
    if not ids or min(ids) < 0 or max(ids) >= len(a["tokens"]):
        raise ValueError("sample ID outside exported reference cache")
    cpu = [a[k][list(ids)] for k in KEYS[:3]]
    witnesses = []
    for j, i in enumerate(ids):
        digest = hashlib.sha256()
        for column in cpu:
            digest.update(column[j].tobytes())
        witnesses.append([i,int(cpu[-1][j].sum()),digest.hexdigest()])
    return CachedBatch(*(torch.from_numpy(v).to(device=device, dtype=dtype)
                         for v,dtype in zip(cpu,(torch.long,torch.long,torch.float32))),witnesses)


def export_reference(spec_path, soft_root, output):
    """Run in the reference image with the reference argument parser and dataset builder."""
    from .eval_config import validate_spec
    root, out = Path(soft_root).resolve(), external(output)
    spec = read(spec_path)
    if spec.get("mode") == "atomic256":
        validate_spec(spec, soft_root=root)
    else:
        validate_spec(spec)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".export-") as tmp:
        payload = Path(tmp) / "cache"
        payload.mkdir()
        _build_reference(spec, Path(spec_path).resolve().parent, root, payload)
        verify_cache(payload)
        payload.rename(out)
    return out / "cache.json"


def _build_reference(spec, spec_dir, root, out):
    import runpy
    import subprocess

    os.environ.update(spec["env"], RANK="0", LOCAL_RANK="0", WORLD_SIZE=str(spec["world_size"]))
    sys.path[:0] = [str(root), str(root/"Megatron-LM"), str(root/"experiments/e2e_eval")]
    from config import train_argv
    # Point runtime-generated data indices into the new external export directory.
    sys.argv = ["pretrain_gpt_nu.py", *train_argv(spec, spec_dir, out)]
    ns = runpy.run_path(str(root/"pretrain_gpt_nu.py"), run_name="chameleon_reference_export")
    args = ns["parse_and_validate_args"](extra_args_provider=ns.get("add_modelopt_args") if ns.get("has_nvidia_modelopt") else None,
                                         args_defaults={"tokenizer_type":"GPT2BPETokenizer"})
    expected_optimizer = dict(optimizer="adam", lr=1e-5,min_lr=1e-6,lr_decay_style="cosine",lr_warmup_iters=0,
                              adam_beta1=.9,adam_beta2=.999,adam_eps=1e-8,weight_decay=.01,clip_grad=1,
                              use_distributed_optimizer=False)
    for key,value in expected_optimizer.items():
        if getattr(args,key,None)!=value:
            raise ValueError(f"unsupported effective optimizer argument {key}={getattr(args,key,None)}")
    if getattr(args,"loss_scale",None) not in (None,1.):
        raise ValueError("unsupported reference loss scaling")
    cfg = ns["core_gpt_dataset_config_from_args"](args)
    if cfg.reset_position_ids or cfg.reset_attention_mask:
        raise ValueError("formal workload requires continuous positions and causal attention")
    count = spec["contract"].get("dataset_iters", spec["train_iters"]) * spec["gbs"]
    ds, _, _ = ns["BlendedMegatronDatasetBuilder"](ns["GPTDataset"], [count,0,0], lambda: True, cfg).build()
    anchors, files = write_cache(ds,count,args.seq_length,out)
    from entrypoint import fingerprint_inputs
    fields = ("num_layers hidden_size ffn_hidden_size num_attention_heads num_query_groups kv_channels "
              "padded_vocab_size layernorm_epsilon attention_dropout hidden_dropout global_batch_size seed "
              "recompute_granularity recompute_method recompute_num_layers "
              "eod_mask_loss reset_position_ids reset_attention_mask init_method_std fp16 bf16 "
              "accumulate_allreduce_grads_in_fp32 main_params_dtype main_grads_dtype exp_avg_dtype exp_avg_sq_dtype").split()
    evidence = dict(input_sha256=fingerprint_inputs(), effective_model={k:str(getattr(args,k,None)) for k in fields},
                    sample_anchors=anchors)
    payload = dict(schema_version=1, reference_contract=spec["contract"], evidence_identity=evidence,
                   files=files, count=count, seq=args.seq_length,optimizer=expected_optimizer,
                   generator_argv=sys.argv,loss_scale=getattr(args,"loss_scale",None),
                   lr_decay_iters=args.lr_decay_iters or spec["train_iters"], per_token=bool(args.calculate_per_token_loss),
                   source_commit=subprocess.check_output(["git","-c",f"safe.directory={root.as_posix()}",
                                                          "-C",str(root),"rev-parse","HEAD"],text=True).strip())
    if spec["mode"] == "atomic256":
        publish_shared_metadata(out, args, payload)
    save(out/"cache.json",payload)


def publish_shared_metadata(out, args, payload):
    """Publish the ResiHP view of the very same five arrays."""
    np.save(out / "sample_ids.npy", np.arange(payload["count"], dtype=np.int64))
    files = payload["files"]
    files["sample_ids"] = file_hash(out / "sample_ids.npy")
    save(out / "samples.json", dict(schema_version=1, seq_length=args.seq_length, seed=args.seed,
         split=args.split, generator_version=payload["source_commit"], eod_mask_loss=args.eod_mask_loss,
         input_sha256=payload["evidence_identity"]["input_sha256"],
         arrays={k:dict(file=k+".npy", sha256=v) for k,v in files.items()}))
    keys = ("adam_beta1 adam_beta2 adam_eps weight_decay lr min_lr lr_decay_style lr_warmup_iters "
            "clip_grad init_method_std reset_position_ids reset_attention_mask eod_mask_loss "
            "calculate_per_token_loss").split()
    effective = {k:getattr(args, k) for k in keys}
    for k in ("main_params_dtype", "main_grads_dtype", "exp_avg_dtype", "exp_avg_sq_dtype"):
        if getattr(args, k) != torch.float32:
            raise ValueError(f"unsupported shared optimizer dtype: {k}")
        effective[k] = "fp32"
    effective.update(lr_decay_iters=payload["lr_decay_iters"], sample_arrays_sha256=files,
                     decoupled_weight_decay=getattr(args, "decoupled_weight_decay", True),
                     apply_wd_to_qk_layernorm=getattr(args, "apply_wd_to_qk_layernorm", False),
                     scaled_init=not getattr(args, "init_method_xavier_uniform", False))
    save(out / "effective.json", effective)
    payload["metadata_sha256"] = {name:file_hash(out / name) for name in ("samples.json", "effective.json")}

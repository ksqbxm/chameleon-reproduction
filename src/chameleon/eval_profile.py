"""Compose full-model metadata from measured stage-local profiles."""
from dataclasses import asdict
from itertools import chain

from .contracts import stable_hash
from .model import model_module_order
from .profiler import validate_snapshot


def compose(config, profiles, calibration):
    selected = [p for p in profiles if p and p["identity"]["parallel"]["rank"] < p["identity"]["parallel"]["pp_size"]]
    profile = assemble(selected, calibration)
    if (profile["identity"]["config_hash"] != stable_hash(asdict(config)) or
            profile["identity"]["module_order"] != list(model_module_order(config))):
        raise ValueError("measured stages do not cover the requested configuration")
    validate_snapshot(profile, profile["identity"])
    return profile


def assemble(selected, calibration):
    if not selected:
        raise ValueError("no measured pipeline stages")
    first = selected[0]["identity"]
    parallel = first["parallel"]
    if [p["identity"]["parallel"]["rank"] for p in selected] != list(range(parallel["pp_size"])):
        raise ValueError("a complete measured pipeline is required")
    modules, metrics, shapes = {}, {}, []
    for p in selected:
        ident = p["identity"]
        if (ident["config_hash"]!=first["config_hash"] or p["steps"][-1]["step_id"]!=selected[0]["steps"][-1]["step_id"] or
            any(ident["parallel"][k]!=parallel[k] for k in ("pp_size","dp_size")) or
            any(v!=first["device"].get(k) for k,v in ident["device"].items() if k!="index")):
            raise ValueError("incompatible stage profiles")
        mem = p["steps"][-1]["memory"]
        if modules.keys() & mem["modules"].keys():
            raise ValueError("multiple measurements of one pipeline stage")
        modules.update(mem["modules"])
        shapes.append(p["identity"]["model_hash"])
        for k,v in p["metrics"].items():
            if k.startswith("modules.") and not k.startswith("modules.loss_and_runtime."):
                metrics[k]=v
    # Include the loss workspace on the output stage.
    loss = selected[-1]["metrics"]["modules.loss_and_runtime.saved_activation_bytes"]
    metrics["modules.loss_and_runtime.saved_activation_bytes"]=loss
    order = [m for p in selected for m in p["identity"]["module_order"]]
    identity = dict(config_hash=first["config_hash"], model_hash=stable_hash(shapes),
                    module_parameter_bytes={m:v["parameter_bytes"] for m,v in modules.items()},
                    module_order=list(order),device=selected[0]["identity"]["device"],parallel=selected[0]["identity"]["parallel"])
    profile = dict(schema_version=4,identity=identity,metrics=metrics,stage_profiles=selected,
                   steps=[dict(step_id=selected[0]["steps"][-1]["step_id"],trace=list(chain.from_iterable(p["steps"][-1]["trace"] for p in selected)),
                               memory=dict(modules=modules,kind=selected[0]["steps"][-1]["memory"]["kind"]))],
                   calibrations=calibration if isinstance(calibration,list) else [calibration])
    return profile

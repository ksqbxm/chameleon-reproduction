import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from chameleon import cluster, eval_config, eval_preflight
from chameleon.eval_io import read
from chameleon.contracts import stable_hash


@pytest.mark.parametrize("world,samples", [(32,[160,224]), (64,[448])])
def test_independent_workloads(tmp_path, monkeypatch, world, samples):
    monkeypatch.setenv("SOFT_REPO",str(tmp_path/"absent"))
    monkeypatch.setenv("PYTHON",Path(sys.executable).as_posix())
    cfg=eval_config.generate(None,world,None,tmp_path)
    assert cfg["cluster"]["controller_port"]==0
    specs=[read(row["reference_spec"]) for row in cfg["matrix"]]
    assert [s["train_iters"]*world for s in specs] == samples
    for s in specs:
        assert s["gbs"] == world and s["contract"]["lr_decay_iters"] == 18
        assert s["workload_id"] == stable_hash(s["contract"])
        assert s["faults"] == ([] if s["case_id"]=="no_fault" else
                                [dict(event_id=0,iteration=2,inject_step=3,kill_ranks=[13])])
        assert s["contract"]["steady_window"] == ([[],[5,6,7]] if s["faults"] else [[3,4,5]])
        with pytest.raises(ValueError):
            eval_config.validate_spec(dict(s,seed=0))
    with pytest.raises(ValueError,match="changed local"):
        eval_config.check_local(dict(cfg,contract_source_sha256="changed"))
    command=[sys.executable,"-S","scripts/run_eval_matrix.py","dry-run","--cache-root",
             str(tmp_path/"cache"),"--config",str(tmp_path/"config.json")]
    raw=subprocess.check_output(command,text=True,encoding="utf-8")
    assert "SOFT_REPO" not in raw and "eval-export-contract" not in raw
    assert raw.count(" supervise ") == len(samples)
    assert raw.count("TORCH_COMPILE_DISABLE=1") == len(samples)
    assert not (tmp_path/"cache").exists()


def test_initial_layout_and_real_idle_probe():
    from chameleon.qwen import QwenConfig
    c=QwenConfig(152064,4096,36,32,12288,8,128,32,"cache",7,1e-5)
    _,layout=eval_config.partition(eval_config.layout_costs(c),8,8)
    assert [sum(m.startswith("blocks.") for m in stage) for stage in layout]==[2,3,4,4,5,6,7,5]
    assert layout[0][0]=="embedding" and layout[-1][-2:]==("final_norm","lm_head")
    assert eval_preflight.idle_nodes("a12r1n09 TRUE_IDLE\nother BUSY",["a12r1n09","other"],1)==["a12r1n09"]


def test_authkey_refreshes_directory_and_syncs(tmp_path,monkeypatch):
    path=tmp_path/"new"/"cluster.authkey"
    calls=[]
    sync=os.fsync
    monkeypatch.setattr(os,"fsync",lambda fd: (calls.append("sync"),sync(fd))[-1])
    cluster._write_authkey(path,b"example")
    assert calls[0]=="sync"
    ls=os.listdir
    monkeypatch.setattr(os,"listdir",lambda p: (calls.append(p),ls(p))[-1])
    assert cluster._read_authkey(path,time.monotonic()+1)==b"example"
    assert path.parent in calls


def test_shared_cache_metadata_and_corruption(tmp_path):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from chameleon.eval_io import save
    from chameleon.eval_data import check_shared_inputs, publish_shared_metadata, verify_cache, write_cache
    spec=read(eval_config.LOCAL/"32g/no_fault.json")
    c=spec["contract"]
    count=c["dataset_iters"]*c["gbs"]
    ids=np.arange(2048,dtype=np.int16)
    _,files=write_cache([dict(tokens=ids,labels=ids,position_ids=ids,loss_mask=np.ones(2048))]*count,
                        count,2048,tmp_path)
    opt=dict(optimizer="adam",lr=1e-5,min_lr=1e-6,lr_decay_style="cosine",lr_warmup_iters=0,
             adam_beta1=.9,adam_beta2=.999,adam_eps=1e-8,weight_decay=.01,clip_grad=1.,use_distributed_optimizer=False)
    args=SimpleNamespace(**opt,init_method_std=.02,reset_position_ids=False,reset_attention_mask=False,
                         calculate_per_token_loss=False,eod_mask_loss=False,seed=1234,split="98,1,1",
                         seq_length=2048,main_params_dtype=torch.float32,main_grads_dtype=torch.float32,
                         exp_avg_dtype=torch.float32,exp_avg_sq_dtype=torch.float32)
    cache=dict(files=files,source_commit="old-export",reference_contract=c,lr_decay_iters=18,
               count=count,per_token=False,optimizer=opt,evidence_identity=dict(input_sha256={"data":"fixture"}))
    publish_shared_metadata(tmp_path,args,cache)
    save(tmp_path/"cache.json",cache)
    verify_cache(tmp_path)
    check_shared_inputs(tmp_path,spec,cache)
    save(tmp_path/"effective.json",dict(read(tmp_path/"effective.json"),lr_decay_iters=576))
    with pytest.raises(ValueError,match="hash"):
        verify_cache(tmp_path)
    with pytest.raises(ValueError,match="lr_decay_iters"):
        check_shared_inputs(tmp_path,spec,cache)

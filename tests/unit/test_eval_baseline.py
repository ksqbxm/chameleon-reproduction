from itertools import combinations

import pytest
import torch
import torch.nn.functional as F
from chameleon.eval_config import candidates, layout_costs, partition
from chameleon.eval_data import (arrays, cache_batch, effective_count,
                                 write_cache)
from chameleon.eval_run import stages
from chameleon.model import model_module_order
from chameleon.qwen import QwenConfig, QwenStage


def small():
    return QwenConfig(19, 8, 3, 4, 12, 2, 4, 8, "", 20, 1e-5, sequence_length=5, dropout=0)


def test_qwen_attention_matches_independent_causal_gqa():
    c=small()
    block=QwenStage(c, ("blocks.0",), "cpu", torch.float32).blocks["0"]
    attention=block.attention
    x=torch.randn(1,5,8,requires_grad=True)
    def project(linear, norm, heads):
        y=F.linear(x,linear.weight).reshape(1,5,heads,4).transpose(1,2)
        if norm is None:
            return y
        y=y*(y.square().mean(-1,keepdim=True)+c.eps).rsqrt()*norm.weight
        angle=torch.arange(5)[:,None]*torch.tensor([1.,.001])[None,:]
        left,right=y.chunk(2,-1)
        return torch.cat([left*angle.cos()-right*angle.sin(), right*angle.cos()+left*angle.sin()],-1)
    q=project(attention.q,attention.q_norm,4)
    k=project(attention.k,attention.k_norm,2)
    v=project(attention.v,None,2)
    expected=torch.cat([F.scaled_dot_product_attention(q[:,i:i+1],k[:,i//2:i//2+1],v[:,i//2:i//2+1],
                                                        is_causal=True) for i in range(4)], dim=1)
    expected=F.linear(expected.transpose(1,2).reshape(1,5,16),attention.o.weight)
    actual=attention(x)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(),x)[0],torch.autograd.grad(expected.sum(),x)[0])


def test_partition_matches_exhaustive_oracle_and_bounds():
    c=small()
    rows=layout_costs(c)
    options=list(candidates(rows,c.global_batch_size,8,10**12,"group"))
    assert [r["pp"] for r in options]==[1,2,4]
    for opt in options:
        pp,ga=opt["pp"],opt["ga"]
        peak,_=partition(rows,pp,ga)
        def evaluate(cuts):
            result=[]
            for i,(a,b) in enumerate(zip((0,*cuts),(*cuts,len(rows)))):
                s=rows[a:b]
                result.append(sum(r["static"] for r in s)+sum(r["activation"] for r in s)*min(ga,pp-i)
                              +sum(max(r[k] for r in s) for k in ("temporary","communication","recovery_reserve")))
            return max(result)
        assert peak==min(evaluate(cuts) for cuts in combinations(range(1,len(rows)),pp-1))
        assert tuple(m for s in opt["stage_modules"] for m in s)==model_module_order(c)
        assert all(opt["stage_modules"]) and opt["ga"]*opt["dp"]==8
    assert len({r["layout_id"] for r in options})==3
    assert all(r["status"]=="estimated_infeasible" for r in candidates(rows,c.global_batch_size,8,1,"group"))
    assert options[0]["status"]=="unverified"


def test_cache_positions_masks_and_reference_ids(tmp_path):
    seq=torch.arange(5)
    data=[dict(tokens=seq+i,labels=seq+i+1,position_ids=seq,loss_mask=(seq>=i%5).float()) for i in range(12)]
    anchors,_=write_cache(data,12,5,tmp_path)
    assert set(anchors)==set(map(str,range(8)))
    ids=[7,1,9]
    sample=cache_batch(str(tmp_path),ids,"cpu")
    torch.testing.assert_close(sample.targets,torch.stack([data[i]["labels"] for i in ids]))
    assert effective_count(str(tmp_path),ids)==sum(data[i]["loss_mask"].sum() for i in ids)
    assert not arrays(str(tmp_path))["tokens"].flags.writeable
    data[0]["position_ids"]=seq+1
    with pytest.raises(ValueError,match="reset position"):
        write_cache(data,12,5,tmp_path/"invalid")


def test_32b_metadata_without_materializing_weights():
    c=QwenConfig(152064,5120,64,64,25600,8,128,64,"",101,1e-6,recompute=True)
    stage=QwenStage(c,("blocks.23",),"meta",torch.bfloat16)
    assert all(p.is_meta and p.dtype==torch.bfloat16 for p in stage.parameters())
    attn=stage.blocks["23"].attention
    assert attn.q.weight.shape==(8192,5120) and attn.k.weight.shape==(1024,5120)
    assert attn.o.weight.shape==(5120,8192) and all("blocks.23." in n for n,_ in stage.named_parameters())


def test_transfer_coloring_matches_explicit_conflict_graph():
    import random

    from chameleon.coloring import conflict_graph, dsatur, transfer_rounds
    for seed in range(8):
        rng=random.Random(seed)
        edges={str(i):tuple(rng.sample(list("abcdefg"),2)) for i in range(47)}
        assert transfer_rounds(edges)==dsatur(conflict_graph(edges))


def test_first_post_recovery_step_excluded():
    rows=[dict(stage=int(i>10),recovery=i==11,iteration=i,compute_s=None if i==11 else i,samples=8,tokens=40,
               peak_allocated_bytes=None) for i in range(1,22)]
    before,after=stages(rows,[{}])
    assert before["t_s"]==8 and after["t_s"]==19
    assert after["window_iterations"]==list(range(17,22))
    assert stages(rows[:15],[{}])[1]["t_s"] is None
    assert stages(rows[:16],[{}])[1]["window_iterations"]==[14,15,16]



def test_interrupted_export_is_retryable_and_published_cache_is_immutable(tmp_path,monkeypatch):
    from chameleon import eval_config, eval_data
    seq=torch.arange(4)
    data=[dict(tokens=seq+i,labels=seq+i+1,position_ids=seq,loss_mask=torch.ones(4)) for i in range(8)]
    spec=tmp_path/"spec.json"
    spec.write_text("{}")
    out=tmp_path/"exports"/"cache"
    monkeypatch.setattr(eval_config,"validate_spec",lambda s: None)
    def build(s,spec_dir,root,payload):
        _,files=write_cache(data,8,4,payload)
        if not published:
            raise RuntimeError("interrupted export")
        eval_data.save(payload/"cache.json",dict(files=files))
    monkeypatch.setattr(eval_data,"_build_reference",build)
    published=False
    with pytest.raises(RuntimeError,match="interrupted export"):
        eval_data.export_reference(spec,tmp_path,out)
    assert not list(out.parent.iterdir())
    published=True
    manifest=eval_data.export_reference(spec,tmp_path,out)
    assert manifest==out/"cache.json" and eval_data.verify_cache(out)==eval_data.file_hash(manifest)
    with pytest.raises(FileExistsError):
        eval_data.export_reference(spec,tmp_path,out)


def test_node_capacity_checks_every_byte_even_if_manifests_are_identical(tmp_path):
    import shutil

    from chameleon.cluster import NodeAgent
    from chameleon.eval_data import KEYS, file_hash, save
    first,second=tmp_path/"node0",tmp_path/"node1"
    first.mkdir()
    for k in KEYS:
        (first/(k+".npy")).write_bytes(b"identical payload")
    save(first/"cache.json",dict(files={k:file_hash(first/(k+".npy")) for k in KEYS}))
    shutil.copytree(first,second)
    (second/"labels.npy").write_bytes(b"identical payloae")
    agent=NodeAgent("localhost",1,b"test")
    assert agent.handle(dict(command="capacity",cache_dir=first))[0]["cache_manifest_sha256"]==file_hash(second/"cache.json")
    with pytest.raises(ValueError,match="labels cache file hash mismatch"):
        agent.handle(dict(command="capacity",cache_dir=second))


def test_full_block_recompute_preserves_dropout_and_gradients(monkeypatch):
    from dataclasses import replace

    import chameleon.qwen as qwen

    config = replace(small(), dropout=0.2)
    order = model_module_order(config)
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    calls = []
    original = qwen.checkpoint

    def check(block, *args, **kw):
        calls.append(block.__self__)
        return original(block, *args, **kw)

    monkeypatch.setattr(qwen, "checkpoint", check)
    plain = QwenStage(config, order, "cpu", torch.float32)
    full = QwenStage(replace(config, recompute=True), order, "cpu", torch.float32)
    for m in (plain, full):
        m.zero_grad()
        y = m(tokens, [13])
        y.sum().backward()
        if m is plain:
            expected = y.detach()
        else:
            torch.testing.assert_close(y, expected)
    assert calls == list(full.blocks.values())
    for a, b in zip(plain.parameters(), full.parameters()):
        torch.testing.assert_close(a.grad,b.grad)

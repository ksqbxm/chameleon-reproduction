"""Run once inside each of the two existing smoke containers, before training."""
from datetime import timedelta
import hmac
import os
from pathlib import Path
import sys
import time

from chameleon import cluster


TIMEOUT = timedelta(seconds=120)
PAIR = [0, 8]


def check_sum(rank, label, expected, group=None):
    import torch
    import torch.distributed as dist

    value = torch.tensor([rank + 1], device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    start = time.perf_counter()
    dist.all_reduce(value, op=dist.ReduceOp.SUM, group=group)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    actual = value.item()
    if actual != expected:
        raise RuntimeError(f"NCCL {label} rank {rank}: expected {expected}, got {actual}")
    if rank == 0:
        line = f"NCCL {label} all_reduce sum={actual:g} rank0_elapsed_ms={elapsed_ms:.3f}"
        print(line, flush=True)
        return line


def worker(local_rank, index, host, port, log):
    import torch
    import torch.distributed as dist

    rank = 8 * index + local_rank
    torch.cuda.set_device(local_rank)
    store = cluster.tcp_store(host, port, is_master=False, timeout=TIMEOUT)
    # As in training, avoid device_id so RCCL does not require ncclCommSplit.
    dist.init_process_group("nccl", store=store, rank=rank, world_size=16, timeout=TIMEOUT)
    try:
        world = check_sum(rank, "world[16]", 136)
        pair = dist.new_group(ranks=PAIR, backend="nccl", timeout=TIMEOUT)
        if rank in PAIR:
            subgroup = check_sum(rank, "subgroup[0,8]", 10, pair)
        # Keep all ranks alive through both checks without another GPU collective.
        store.set(f"ok/{rank}", "1")
        store.wait([f"ok/{r}" for r in range(16)])
        if rank == 0:
            log.write_text(f"{world}\n{subgroup}\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main(log):
    import torch
    import torch.multiprocessing as mp

    index = int(os.environ["CHAMELEON_NODE_INDEX"])
    if index not in (0, 1) or torch.cuda.device_count() != 8:
        raise RuntimeError("cross-job smoke requires two nodes with eight visible GPUs each")
    host = cluster.controller_host()
    key = hmac.digest(cluster._chain_key(), b"cross-job-nccl", "sha256")
    if index == 0:
        store = cluster.tcp_store(host, 0, is_master=True, timeout=TIMEOUT)
        port = store.port
        with cluster._bootstrap_listener(host, key, port) as server:
            server.settimeout(TIMEOUT.total_seconds())
            with server.accept()[0] as peer:
                peer.sendall(cluster._endpoint_frame(key, port))
    else:
        port = cluster._discover_endpoint(host, key, time.monotonic() + TIMEOUT.total_seconds())
        store = cluster.tcp_store(host, port, is_master=False, timeout=TIMEOUT)

    mp.spawn(worker, args=(index, host, port, log), nprocs=8, join=True)
    # Keep the head store alive until all remote workers have also exited.
    if index == 0:
        store.wait(["peer_done"])
    else:
        store.set("peer_done", "1")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

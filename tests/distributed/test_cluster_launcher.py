"""Real relayed multi-node control path, exercised with two agents on one host.

These tests always use CPU/Gloo regardless of --device: they validate the launch and
control layer (frame relay, TCPStore rendezvous, RemoteProcess supervision, node audit),
not a backend. Two agents on one host cannot own distinct GPUs, so a CUDA run here would
place two ranks on the same card.
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from chameleon import ClusterState, ModelConfig, WorkerIdentity
from chameleon.cluster import ClusterLauncher
from chameleon.process_control import reserve_tcp_ports
from chameleon.runtime import DistributedRuntime, SymmetricTopology


ARTIFACT_DIR = "artifacts/test-results"
STAGES = (("embedding", "blocks.0"), ("blocks.1", "final_norm", "lm_head"))


def test_back_to_back_dynamic_launches_with_live_agents(tmp_path):
    import json
    import socket
    import chameleon
    from chameleon.process_control import audit_tcp_ports

    env=dict(os.environ,PYTHONPATH=str(Path(chameleon.__file__).resolve().parents[1]))
    # Keep another controller and rendezvous alive throughout all three launches.
    other=ClusterLauncher(1,host="127.0.0.1",artifact_dir=tmp_path/"busy")
    try:
        busy={other.port,other.store_spec("other")[2]}
        for i in range(3):
            root=tmp_path/str(i)
            agent=subprocess.Popen([sys.executable,"-m","chameleon.cluster","--controller","127.0.0.1:0",
                "--artifact-dir",str(root),"--timeout-s","20","--devices","1"],env=env)
            try:
                launcher=ClusterLauncher(1,host="127.0.0.1",artifact_dir=root,timeout_s=20)
                try:
                    assert launcher._socket.getsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR)
                    launcher.start()
                    ports={launcher.port,launcher.store_spec("first")[2]}
                    assert len(ports)==2 and 0 not in ports and not ports & busy
                    assert launcher.store_spec("next")[2]==launcher.store_port
                finally:
                    launcher.close()
                assert agent.wait(timeout=20)==0
                audit=json.loads((root/"shutdown.json").read_text())
                assert audit["clean"] and len(audit["agents"])==1
                assert not (root/"cluster.authkey").exists()
                assert audit_tcp_ports(ports)==(False,True)
            finally:
                if agent.poll() is None:
                    agent.kill()
                    agent.wait(timeout=10)
    finally:
        other.close()


def _config():
    return ModelConfig(vocab_size=7, hidden_size=4, num_layers=2, num_heads=1,
                       sequence_length=3, global_batch_size=11, micro_batch_size=2)


def _topology(workers=4):
    identities = tuple(WorkerIdentity(f"relayed-{20 - rank}", rank, 2)
                       for rank in reversed(range(workers)))
    return SymmetricTopology(ClusterState(identities, 11, generation=2), _config(), STAGES)


@pytest.fixture
def cluster():
    """Two real agent processes and a controller launcher; devices are declared, not required."""
    import chameleon

    source = str(Path(chameleon.__file__).resolve().parents[1])
    port, store_port = reserve_tcp_ports(2)
    Path(ARTIFACT_DIR).mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONPATH=source)
    agents = [subprocess.Popen(
        [sys.executable, "-m", "chameleon.cluster", "--controller", f"127.0.0.1:{port}",
         "--artifact-dir", ARTIFACT_DIR, "--devices", "2", "--timeout-s", "120"],
        env=environment) for _ in range(2)]
    launcher = None
    try:
        launcher = ClusterLauncher(2, host="127.0.0.1", port=port, store_port=store_port,
                                   artifact_dir=ARTIFACT_DIR, timeout_s=120).start()
        yield launcher
    finally:
        if launcher is not None:
            report=launcher.close()
            assert report["clean"] and not report["port_listening"] and report["port_reusable"]
        for agent in agents:
            try:
                assert agent.wait(timeout=30) == 0
            finally:
                if agent.poll() is None:
                    agent.kill()
                    agent.wait(10)
        assert not Path(ARTIFACT_DIR, "cluster.authkey").exists()
        assert not list(Path(ARTIFACT_DIR).glob("cluster-probe-*.json"))


def test_registration_places_ranks_on_both_nodes(cluster):
    assert [agent.devices for agent in cluster.agents] == [2, 2]
    assert cluster.placement(4) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    with pytest.raises(RuntimeError, match="cluster has 4 devices for 5 ranks"):
        cluster.placement(5)
    assert cluster.store_spec("generation-7") == ("tcp", "127.0.0.1", cluster.store_port,
                                                  "generation-7")


def test_cross_node_calibration_on_two_cpu_agents(cluster):
    from chameleon.transfer_calibration import cross_node_calibration, calibration_times_s
    report = cross_node_calibration(cluster, "cpu", (4, 65536), 4, iterations=1)
    times, bootstrap = calibration_times_s(report)
    assert bootstrap > 0 and all(t > 0 for t in times.values()) and len(times) == 4
    assert list(report["audit"]["worker_nodes"].values()) == [0,0,1,1]
    assert all(not r["leaked_pids"] for r in cluster.audit())


def test_relayed_workers_train_and_match_the_independent_reference(cluster):
    import torch
    from chameleon.model import build_initial_model
    from chameleon.reference import ReferenceTrainer

    topology = _topology()
    runtime = DistributedRuntime(topology, device="cpu", artifact_dir=ARTIFACT_DIR,
                                 lr=.007, weight_decay=.125, launcher=cluster)
    with runtime:
        assert len({row["pid"] for row in runtime.ready}) == 4
        assert [row["pid"] for row in runtime.ready] == [p.pid for p in runtime.processes]
        steps = [runtime.train_step() for _ in range(2)]
        assert runtime.state.committed_global_step == 2
        assert all(process.is_alive() for process in runtime.processes)
    audit = runtime.audit
    assert audit["clean"] and not audit["leaked_pids"]
    assert audit["rendezvous_backend"] == "TCPStore"
    assert audit["rendezvous_port"] == cluster.store_port
    assert audit["rendezvous_file"] is None and audit["rendezvous_files"] == []
    assert len(audit["nodes"]) == 2
    assert sorted(rank for node in audit["nodes"] for rank in node["workers"]) == [0, 1, 2, 3]
    assert all(not node["leaked_pids"] and "error" not in node for node in audit["nodes"])
    assert all(worker["exitcode"] == 0 for worker in audit["workers"])

    torch.set_num_threads(1)
    reference = ReferenceTrainer(build_initial_model(_config()),
                                 ClusterState((WorkerIdentity("reference", 0, 0),), 11),
                                 lr=.007, weight_decay=.125)
    expected = [reference.train_step() for _ in range(2)]
    for actual, wanted in zip(steps, expected):
        assert actual["sample_ids"] == list(wanted.sample_ids)
        assert actual["global_sample_count"] == wanted.global_sample_count
        assert actual["loss_global_sum"] == pytest.approx(wanted.loss_global_sum,
                                                          rel=1e-8, abs=1e-10)


def test_remote_process_reports_a_real_kill_and_audits_it(cluster):
    from chameleon.runtime import RuntimeErrorWithAudit

    runtime = DistributedRuntime(_topology(), device="cpu", artifact_dir=ARTIFACT_DIR,
                                 lr=.007, weight_decay=.125, launcher=cluster)
    with pytest.raises(RuntimeErrorWithAudit):
        with runtime:
            runtime.train_step()
            victim = runtime.processes[1]
            victim.kill()
            victim.join(30)
            assert not victim.is_alive()
            assert victim.exitcode not in (None, 0)
            # The relay must close by itself, so the controller sees EOF before sending anything;
            # otherwise a crash mid-step is only noticed at the deadline.
            assert runtime.connections[1].poll(10)
            with pytest.raises(EOFError):
                runtime.connections[1].recv_bytes()
            runtime.train_step()
    assert runtime.audit["workers"][1]["exitcode"] == victim.exitcode
    assert not runtime.audit["leaked_pids"]


def test_launcher_survives_a_peer_with_a_stale_authkey():
    """A crashed run can leave its authkey behind; an agent still using it must not kill start()."""
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Client
    import threading
    from chameleon.cluster import AUTHKEY_FILE, probe_name
    from chameleon.process_control import write_json_atomic

    port, store_port = reserve_tcp_ports(2)
    launcher = ClusterLauncher(1, host="127.0.0.1", port=port, store_port=store_port,
                               artifact_dir=ARTIFACT_DIR, timeout_s=30)
    started = {}
    thread = threading.Thread(target=lambda: started.update(launcher=launcher.start()))
    thread.start()
    agent = None
    try:
        with pytest.raises(AuthenticationError):
            Client(("127.0.0.1", port), authkey=b"stale authkey from a crashed run")
        key = bytes.fromhex(Path(ARTIFACT_DIR, AUTHKEY_FILE).read_text(encoding="ascii"))
        write_json_atomic(Path(ARTIFACT_DIR, probe_name("fake-node", 1)), {})
        agent = Client(("127.0.0.1", port), authkey=key)
        agent.send({"role": "agent", "host": "fake-node", "pid": 1, "devices": 1})
        thread.join(30)
        assert started["launcher"] is launcher
        assert [registered.host for registered in launcher.agents] == ["fake-node"]
    finally:
        if agent is not None:
            agent.close()
        thread.join(30)
        launcher.close()
    assert not Path(ARTIFACT_DIR, AUTHKEY_FILE).exists()
    assert not Path(ARTIFACT_DIR, probe_name("fake-node", 1)).exists()


def _cpu_profile(config):
    """Independent metadata/timings for the decision; its tensors are destroyed before startup."""
    import torch
    from chameleon.model import build_initial_model
    from chameleon.profiler import Profiler, train_profile_step

    torch.set_num_threads(1)
    model = build_initial_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.007, weight_decay=.125, amsgrad=False)
    state = ClusterState((WorkerIdentity("profile", 0, 0),), config.global_batch_size)
    state, _ = train_profile_step(model, optimizer, state)
    profiler = Profiler(model, optimizer)
    for _ in range(2):
        state, _ = train_profile_step(model, optimizer, state, profiler=profiler)
    profile = profiler.snapshot()
    del profiler, optimizer, model
    return profile


def test_relayed_recovery_rebuilds_groups_through_a_new_store_prefix(cluster):
    """A real kill and dynamic migration across the relayed control path and TCPStore."""
    from conftest import _kill_workers, _recovery_decision

    config = _config()
    profile = _cpu_profile(config)
    workers = tuple(WorkerIdentity(f"survivor-{20 - rank}", rank, 4) for rank in reversed(range(4)))
    topology = SymmetricTopology(ClusterState(workers, 11, generation=4), config,
                                 (("embedding",), ("blocks.0", "blocks.1", "final_norm", "lm_head")))
    runtime = DistributedRuntime(topology, device="cpu", artifact_dir=ARTIFACT_DIR,
                                 lr=.007, weight_decay=.125, launcher=cluster)
    with runtime:
        for _ in range(3):
            runtime.train_step()
        runtime.inspect_state()
        failure, killed = _kill_workers(runtime, (1,), timeout_s=30)
        assert killed[0]["exitcode"] not in (None, 0)
        decision = _recovery_decision(runtime.recovery_state(failure), profile)
        recovered = runtime.recover(failure, decision)
        assert recovered["generation"] == 5 and recovered["policy"] == "dynamic"
        assert [row["store"] for row in recovered["joined"]] == [
            str(("tcp", "127.0.0.1", cluster.store_port, "generation-5"))] * 3
        assert runtime.state.committed_global_step == 3
        for _ in range(2):
            runtime.train_step()
        assert runtime.state.committed_global_step == 5
    audit = runtime.audit
    assert audit["clean"] and not audit["leaked_pids"]
    assert audit["rendezvous_backend"] == "TCPStore" and audit["rendezvous_files"] == []
    assert len(audit["workers"]) == 4 and all(not row["alive"] for row in audit["workers"])
    assert all(not node["leaked_pids"] and "error" not in node for node in audit["nodes"])

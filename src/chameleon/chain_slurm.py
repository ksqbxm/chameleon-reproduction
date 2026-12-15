"""Choose physical nodes for one chain, strictly from the supplied allocations."""
import getpass
from pathlib import Path
import re
import subprocess

from .eval_io import save
from .eval_preflight import idle_command, idle_nodes, nodes_for


def _remaining(value):
    if value == "UNLIMITED":
        return None
    # Slurm %L uses [days-]hours:minutes:seconds or minutes:seconds.
    match = re.fullmatch(r"(?:(?:(\d+)-)?(\d+):)?([0-5]?\d):([0-5]?\d)", value)
    if not match:
        raise ValueError(f"unknown remaining time {value}")
    days, hours, minutes, seconds = map(int, match.groups("0"))
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def _allocation(job, required_s, info):
    argv = ["squeue", "-h", "--jobs=" + job, "-u", getpass.getuser(), "-o", "%i|%T|%L|%D|%N"]
    reply = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
    rows = [line.strip().split("|") for line in reply.stdout.splitlines() if line.strip().startswith(job + "|")]
    if reply.returncode or len(rows) != 1:
        raise ValueError(f"allocation unavailable {reply.stderr.strip()}")
    _, state, remaining, size, hosts = rows[0]
    info.update(state=state, remaining=remaining)
    if state != "RUNNING":
        raise ValueError("not RUNNING")
    seconds = _remaining(remaining)
    info.update(remaining_s=seconds)
    if seconds is not None and seconds < required_s:
        raise ValueError(f"requires at least {required_s}s")
    return hosts, int(size)


def _probe(job, hosts, size, info):
    nodes = nodes_for(hosts, size)
    launcher = Path(__file__).resolve().parents[2] / "scripts/launch_chain.py"
    argv = idle_command(job, hosts, size)
    # Run the probe through the launcher so each node also reports its rendezvous IP.
    argv[-1:-1] = ["-B", str(launcher), "--probe"]
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    info.update(argv=argv, stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode)
    if result.returncode:
        raise ValueError(f"check_idle exited {result.returncode}")
    lines, ips = [], {}
    for line in result.stdout.splitlines():
        if line.startswith("CHAMELEON_IP "):
            _, node, ip = line.split()
            if node not in nodes or node in ips:
                raise ValueError("unexpected or duplicated node address")
            ips[node] = ip
        else:
            lines.append(line)
    return {host: ips.get(host) for host in idle_nodes("\n".join(lines), nodes, None)}


def select_nodes(root, jobids, count, required_s, preferred, split_smoke=False, *, fallback=()):
    if (not jobids or len(jobids) != len(set(jobids))
            or not all(re.fullmatch(r"[1-9][0-9]*", job) for job in jobids)):
        raise ValueError("specify distinct positive Slurm job IDs")
    if split_smoke and (len(jobids) != 2 or count != 2):
        raise ValueError("split smoke requires exactly two jobs and two nodes")
    jobs, probes, idle = {}, {}, {}
    for job in jobids:
        info = jobs[job] = {}
        try:
            probes[job] = _allocation(job, required_s, info)
            idle[job] = _probe(job, *probes[job], info)
        except (ValueError, subprocess.SubprocessError) as error:
            info["skip"] = str(error)
    # Probing large allocations takes time. Reject expired or resized allocations.
    for job in list(idle):
        try:
            if _allocation(job, required_s, jobs[job]) != probes[job]:
                raise ValueError("allocation changed during probe")
        except (ValueError, subprocess.SubprocessError) as error:
            jobs[job]["skip"] = str(error)
            del idle[job]

    available = set().union(*idle.values())
    reuse = set()
    if not split_smoke:
        for candidate in (set(preferred), set(fallback)):
            if len(candidate) == count and candidate <= available:
                reuse = candidate
                break
    chosen = {}
    for job, pool in idle.items():
        hosts = set(pool) - chosen.keys()
        if reuse:
            hosts &= reuse
        if split_smoke and not chosen:
            # Leave a shared host available to the second allocation if necessary.
            unique = hosts - idle.get(jobids[1], {}).keys()
            hosts = unique or hosts
        limit = 1 if split_smoke else count - len(chosen)
        for host in sorted(hosts, key=lambda h: (h not in preferred, h not in fallback, h))[:limit]:
            chosen[host] = dict(jobid=job, remaining=jobs[job]["remaining"],
                                remaining_s=jobs[job]["remaining_s"], ip=pool[host])
    selected = dict(sorted(chosen.items()))
    save(root / "preflight/probe.json", dict(required_s=required_s, jobs=jobs, selected=selected))
    for job, info in jobs.items():
        used = sum(row["jobid"] == job for row in selected.values())
        print("JOB", job, info.get("state", "UNKNOWN"), "remaining", info.get("remaining", "?"),
              "nodes", used, info.get("skip", ""), flush=True)
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} eligible idle nodes, need {count}")
    for index, (host, owner) in enumerate(selected.items()):
        print(f"NODE {host} -> JOB {owner['jobid']} ranks {8*index}-{8*index+7}", flush=True)
    return selected

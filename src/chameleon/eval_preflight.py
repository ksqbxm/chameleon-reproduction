"""SOFT fa70f2121fca946d99a55fdbb85ef320b0060de8 preflight.py, using live probes for every allocated node."""
import getpass
import subprocess

from .eval_io import save

IDLE_SCRIPT = "/public/home/qianyj1/harry/lxh/e2e_runs/check_idle.py"


def allocation(table, count, jobid=None):
    eligible = []
    for line in table.splitlines():
        job, size, hosts = line.split()
        if job.isdecimal() and size.isdecimal() and int(size) >= count and (jobid is None or jobid == job):
            eligible.append((int(size), int(job), hosts))
    if not eligible:
        raise ValueError(f"no eligible RUNNING allocation with {count} nodes")
    size, job, hosts = max(eligible)
    return str(job), size, hosts


def idle_nodes(output, expected, count):
    states = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] in states:
            raise ValueError("invalid or duplicate check_idle node record")
        states[parts[0]] = parts[1]
    if set(states) != set(expected):
        raise ValueError("check_idle did not report the selected allocation exactly once")
    idle = sorted(node for node in states if states[node] == "TRUE_IDLE")
    if len(idle) < count:
        raise ValueError(f"only {len(idle)} eligible idle nodes; need {count}")
    return idle[:count]


def idle_command(job, hosts, count):
    return ["srun", "--overlap", f"--jobid={job}", "-w", hosts, "-N", str(count),
            "--ntasks-per-node=1", "python3", IDLE_SCRIPT]


def running_allocations():
    return subprocess.check_output(["squeue", "-h", "-u", getpass.getuser(), "-t", "RUNNING",
                                    "-o", "%i %D %N"], text=True, stdin=subprocess.DEVNULL)


def select_idle(run, count, jobid, nodelist):
    table = running_allocations()
    job, size, hosts = allocation(table, count, jobid)
    nodes = nodes_for(hosts, size)
    if nodelist:
        subset = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True).split()
        if not subset or not set(subset) <= set(nodes) or len(subset) != len(set(subset)):
            raise ValueError("requested nodes outside allocation or duplicated")
        nodes, hosts = subset, nodelist
    if "a14r4n15" in nodes:
        nodes.remove("a14r4n15")
        if len(nodes) < count:
            raise ValueError(f"only {len(nodes)} nodes after excluding a14r4n15; need {count}")
        hosts = ",".join(nodes)
    argv = idle_command(job, hosts, len(nodes))
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    save(run / "preflight/probe.json", dict(job=job, argv=argv, stdout=result.stdout,
                                           stderr=result.stderr, exit_code=result.returncode))
    if result.returncode:
        raise ValueError(f"check_idle exited {result.returncode}")
    return job, idle_nodes(result.stdout, nodes, count), argv


def nodes_for(hosts, count):
    nodes = subprocess.check_output(["scontrol", "show", "hostnames", hosts], text=True).split()
    if len(nodes) != count or len(set(nodes)) != count:
        raise ValueError(f"expected {count} distinct allocated nodes, got {nodes}")
    return nodes

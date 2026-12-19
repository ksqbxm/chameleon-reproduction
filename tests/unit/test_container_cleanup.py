"""Exercise node-local Docker ownership and signal delivery without a daemon or Slurm."""

import json
import subprocess
import sys
from pathlib import Path

WRAPPER = Path(__file__).resolve().parents[2] / "scripts/run_owned_container.sh"


def test_only_own_container_is_removed(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text("""#!/usr/bin/env bash
set -eu
if [[ $1 == rm ]]; then
    [[ $# == 3 && $2 == -f && $3 =~ ^[0-9a-f]{64}$ ]]
    echo "$3" >> removed
    touch "$3.stop"
    exit 0
fi
[[ $1 == run && $2 == --cidfile && ! -e $3 && $4 == --rm && $5 == --init ]]
file=$3 id=$6 mode=$7
[[ $8 == 'argument with spaces' ]]
touch "$id.started"
[[ $mode != create_failure ]] || exit 19
if [[ $mode == late ]]; then
    while [[ ! -e $id.release ]]; do sleep .02; done
fi
if [[ $mode == bad_cid ]]; then printf foreign-name > "$file"; exit 0; fi
cid=$(printf '%064x' "$id")
printf %s "$cid" > "$file"
touch "$id.ready"
if [[ $mode == fail ]]; then exit 17; fi
if [[ $mode == docker_term ]]; then exit 143; fi
if [[ $mode == ok ]]; then exit 0; fi
while [[ ! -e $cid.stop ]]; do sleep .02; done
""", encoding="utf8", newline="\n")
    docker.chmod(0o755)
    script = """
set -eum
export PATH="$PWD:$PATH" TMPDIR="$PWD"
export CHAMELEON_CHAIN_KEY=test-only SLURMD_NODENAME=node7
wrapper=$1
run() { bash "$wrapper" --rm --init "$1" "$2" 'argument with spaces'; }
until_file() {
    for ((i=0; i<300; i++)); do [[ ! -f $1 ]] || return 0; sleep .02; done
    return 1
}
run 1 ok
rc=0; run 6 bad_cid || rc=$?; [[ $rc == 1 ]]
rc=0; run 2 fail || rc=$?; [[ $rc == 17 ]]
rc=0; run 3 create_failure || rc=$?; [[ $rc == 19 ]]
rc=0; run 7 docker_term || rc=$?; [[ $rc == 143 ]]
# Direct background shell processes have individual PIDs and handle SIGINT with job control on.
bash "$wrapper" --rm --init 4 late 'argument with spaces' & p4=$!
bash "$wrapper" --rm --init 5 live 'argument with spaces' & p5=$!
until_file 4.started; until_file 5.ready
kill -TERM "$p4"; touch 4.release
rc=0; wait "$p4" || rc=$?; [[ $rc == 143 ]]
kill -0 "$p5"; [[ ! -e $(printf '%064x' 5).stop ]]
kill -INT "$p5"
rc=0; wait "$p5" || rc=$?; [[ $rc == 130 ]]
"""
    result = subprocess.run(["bash", "-c", script, "bash", WRAPPER.as_posix()], cwd=tmp_path, check=True,
                            timeout=30, stderr=subprocess.PIPE, text=True)
    for status, source in ((143, "docker_wait"), (143, "wrapper_SIGTERM"), (130, "wrapper_SIGINT")):
        assert f"CHAMELEON_EXIT node=node7 status={status} source={source}" in result.stderr
    assert "test-only" not in result.stderr
    assert sorted((tmp_path / "removed").read_text().splitlines()) == [f"{x:064x}" for x in (1, 2, 4, 5, 7)]
    assert not any(p.is_dir() for p in tmp_path.iterdir())

def test_agent_failure_reaches_launcher(tmp_path):
    config = tmp_path / "cluster.json"
    config.write_text(json.dumps({"cluster": {"controller_port": 1234, "controller_interface": "eno1",
                                             "timeout_s": 60, "nodes": 1}, "artifact_dir": "out"}))
    for name, body in (("scontrol", "echo node0"), ("srun", """
case " $* " in
  *" chameleon.cluster "*) exit 17 ;;
  *) exit 0 ;;
esac""")):
        script = tmp_path / name
        script.write_text("#!/usr/bin/env bash\n" + body + "\n", newline="\n")
        script.chmod(0o755)
    proc = subprocess.run(["bash", "-c", 'export PATH="$PWD:$PATH" PYTHON="$2" CHAMELEON_IMAGE=test; '
                           'bash "$1" 1 cluster.json train -w node0 --jobid test --head-ip 127.0.0.1',
                           "bash", WRAPPER.with_name("launch_dcu.sh").as_posix(), Path(sys.executable).as_posix()],
                          cwd=tmp_path, timeout=20)
    assert proc.returncode == 17

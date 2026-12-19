#!/usr/bin/env bash
# Run on the Docker host. Each invocation owns exactly one private cidfile.
set -eu
dir=$(mktemp -d)
file=$dir/container.cid
pid=
signal=0

cleanup() {
    local status=$? cid= error
    trap - EXIT
    trap '' INT TERM
    # A signal can arrive while docker run is creating the container. Leave
    # the client alive until it publishes its CID or exits without creating one.
    while [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null && [[ ! -s $file ]]; do
        sleep 0.05
    done
    # Read after the liveness check: the client may publish the CID immediately before exiting.
    if [[ -s $file ]]; then
        cid=$(<"$file")
        if [[ ! $cid =~ ^[0-9a-f]{64}$ ]]; then
            echo "invalid Docker cidfile: $file" >&2
            if (( status == 0 )); then status=1; fi
        elif ! error=$(docker rm -f "$cid" 2>&1) && [[ $error != *"No such container"* && $error != *"is already in progress"* ]]; then
            printf 'cleanup %s: %s\n' "$cid" "$error" >&2
            if (( status == 0 )); then status=1; fi
        fi
    fi
    rm -f -- "$file"
    rmdir -- "$dir"
    exit "$status"
}
stop() {
    signal=$1
    if [[ -n $pid ]]; then exit "$signal"; fi
}
trap cleanup EXIT
trap 'stop 130' INT
trap 'stop 143' TERM
docker run --cidfile "$file" "$@" &
pid=$!
if (( signal )); then exit "$signal"; fi
status=0
wait "$pid" || status=$?
pid=
exit "$status"

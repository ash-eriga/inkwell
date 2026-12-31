#!/bin/sh
# Fixtures for scripts/wait-for.sh.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT HUP INT TERM
check() {
    want=$1; shift; rc=0
    sh scripts/wait-for.sh "$@" 2>/dev/null || rc=$?
    [ "$rc" -eq "$want" ] || { echo "wait-for $*: expected $want, got $rc" >&2; exit 1; }
}
start=$(date +%s)
sleep 1 & check 0 -t 20 -p $!
(sleep 1; echo 'gate PASSED' > "$tmp/log") & check 0 -t 20 -f "$tmp/log" -g 'PASSED|FAILED'
(echo 'crashed' > "$tmp/crash") & check 1 -t 20 -f "$tmp/crash" -g PASSED -p $!
[ $(($(date +%s) - start)) -lt 15 ] || { echo 'wait-for did not return early' >&2; exit 1; }
check 124 -t 1 -f "$tmp/none" -g x
check 2
check 2 -f "$tmp/log"
check 2 -p 12x
echo 'wait-for fixtures passed'

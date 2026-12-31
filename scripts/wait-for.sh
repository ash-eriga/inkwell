#!/bin/sh
# Block until a background job is done, and return as soon as it is.
#
#   scripts/wait-for.sh [-t SECONDS] -p PID                 the process exits
#   scripts/wait-for.sh [-t SECONDS] -f FILE -g REGEX       a line in FILE matches
#   scripts/wait-for.sh [-t SECONDS] -f FILE -g REGEX -p PID
#
# Exit codes: 0 done, 1 PID exited without a match, 2 usage, 124 timed out.
# With -p alone, 0 means only that the process ended. Check its result yourself.
set -eu
usage() { sed -n '2,10s/^# \{0,1\}//p' "$0" >&2; exit 2; }
timeout=240 pid='' file='' regex=''
while getopts t:p:f:g: opt; do
    case $opt in
        t) timeout=$OPTARG ;; p) pid=$OPTARG ;; f) file=$OPTARG ;; g) regex=$OPTARG ;; *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ $# -eq 0 ] && [ -n "$pid$file" ] || usage
if [ -n "$file" ]; then [ -n "$regex" ] || usage; else [ -z "$regex" ] || usage; fi
case $timeout in ''|*[!0-9]*) usage ;; esac
case $pid in *[!0-9]*) usage ;; esac

alive() { [ -d "/proc/$pid" ] && ! grep -q '^State:[[:space:]]*Z' "/proc/$pid/status" 2>/dev/null; }
matched() { [ -n "$file" ] && grep -Eq -- "$regex" "$file" 2>/dev/null; }

deadline=$(($(date +%s) + timeout))
while :; do
    # Read the process state before the file, so its last lines are never missed.
    running=1
    if [ -n "$pid" ] && ! alive; then running=0; fi
    if matched; then exit 0; fi
    if [ "$running" -eq 0 ]; then
        [ -z "$file" ] && exit 0
        echo "wait-for: process $pid exited and $file has no match for: $regex" >&2
        exit 1
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "wait-for: still waiting after ${timeout}s" >&2
        exit 124
    fi
    sleep 0.5
done

#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<EOF
Usage: ${0##*/} <baseline-commit> [options]

  --depth N | --nodes N | --movetime MS | --tc BASE+INC
                           Search limit (--tc in ms, default: Fischer 8+0.1 s)
  --games N                Maximum even game count (default: 200)
  --threads N              Concurrent match workers (default: 1)
  --hash MIB               Hash per engine (default: 0, use engine defaults)
  --engine-threads N       Threads per engine, when supported
  --evalfile PATH          Candidate EvalFile (alias: --candidate-evalfile)
  --baseline-evalfile PATH Baseline EvalFile
  --openings PATH          Opening suite (default: generate 100 positions)
  --opening-seed N         Shuffle the suite with a fixed seed
  --elo0 E --elo1 E --alpha P --beta P --draw-rate P
  --timeout MS --max-plies N --json
  --candidate-options 'Name=Value;Name=Value'
  --baseline-options 'Name=Value;Name=Value'

Environment defaults: DEPTH, NODES, MOVETIME, TC, GAMES (or ROUNDS),
THREADS (or CONCURRENCY), HASH, ENGINE_THREADS, EVALFILE (or CANDIDATE_EVALFILE),
BASELINE_EVALFILE, OPENINGS, FASTOTHELLO. CLI options override these defaults.
TC uses seconds with up to three decimal places, e.g. TC=8+0.08.
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

tc_milliseconds() {
    LC_ALL=C awk 'BEGIN {
        decimal = "^[0-9]+([.][0-9][0-9]?[0-9]?)?$"
        if (split(ENVIRON["TC"], seconds, /[+]/) != 2 ||
            seconds[1] !~ decimal || seconds[2] !~ decimal) exit 1
        base = sprintf("%.0f", seconds[1] * 1000)
        increment = sprintf("%.0f", seconds[2] * 1000)
        if (base + 0 <= 0 || base + 0 > 2147483647 || increment + 0 > 2147483647) exit 1
        print base "+" increment
    }'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
baseline=$(git -C "$root" rev-parse --verify --end-of-options "$1^{commit}")
shift

games=${GAMES:-${ROUNDS:-200}}
threads=${THREADS:-${CONCURRENCY:-1}}
hash_mib=${HASH:-0}
engine_threads=${ENGINE_THREADS:-}
candidate_evalfile=${CANDIDATE_EVALFILE:-${EVALFILE:-}}
baseline_evalfile=${BASELINE_EVALFILE:-}
openings=${OPENINGS:-}
limit_flag=
limit_value=
match_options=(--candidate-protocol uci --baseline-protocol uci --rule othello)

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --json) match_options+=(--json); shift; continue ;;
        --*=*) option=${1%%=*}; value=${1#*=}; shift ;;
        --*)
            [[ $# -ge 2 && $2 != --* ]] || fail "$1 requires a value"
            option=$1
            value=$2
            shift 2
            ;;
        *) fail "Unexpected argument: $1" ;;
    esac

    case "$option" in
        --depth|--nodes|--movetime|--tc)
            [[ -z $limit_flag ]] || fail "Use only one of --depth, --nodes, --movetime or --tc"
            limit_flag=$option
            limit_value=$value
            ;;
        --games) games=$value ;;
        --threads) threads=$value ;;
        --hash) hash_mib=$value ;;
        --engine-threads) engine_threads=$value ;;
        --evalfile|--candidate-evalfile) candidate_evalfile=$value ;;
        --baseline-evalfile) baseline_evalfile=$value ;;
        --openings) openings=$value ;;
        --opening-seed|--elo0|--elo1|--alpha|--beta|--draw-rate|--timeout|--max-plies|--candidate-options|--baseline-options)
            match_options+=("$option" "$value")
            ;;
        *) fail "Unknown option: $option" ;;
    esac
done

if [[ -z $limit_flag ]]; then
    if [[ -n ${DEPTH:-} ]]; then
        limit_flag=--depth
        limit_value=$DEPTH
    elif [[ -n ${NODES:-} ]]; then
        limit_flag=--nodes
        limit_value=$NODES
    elif [[ -n ${MOVETIME:-} ]]; then
        limit_flag=--movetime
        limit_value=$MOVETIME
    else
        limit_flag=--tc
        limit_value=8000+100
        if [[ -n ${TC:-} ]]; then
            limit_value=$(tc_milliseconds) || fail 'TC requires positive base + non-negative increment in seconds, e.g. TC=8+0.08 (millisecond precision)'
        fi
    fi
fi

for path in "$openings" "$candidate_evalfile" "$baseline_evalfile"; do
    [[ -z $path || -f $path ]] || fail "File not found: $path"
done

if ! fastothello=$(command -v "${FASTOTHELLO:-fastothello}"); then
    fastothello="${FASTOTHELLO:-$HOME/Desktop/c/fastothello/build/fastothello}"
fi
if [[ ! -x $fastothello ]]; then
    printf 'FastOthello not found. Set FASTOTHELLO to its executable path.\n' >&2
    exit 1
fi

mkdir -p "$root/target/sprt"
run=$(mktemp -d "$root/target/sprt/run.XXXXXX")
mkdir "$run/base"
printf 'Baseline %s\nCandidate %s (working tree)\nResults %s\n' "$baseline" "$root" "$run" >&2

git -C "$root" archive "$baseline" | tar -x -C "$run/base"
(cd "$run/base" && cargo build --release --target-dir "$run/base-target")
(cd "$root" && cargo build --release --target-dir "$run/candidate-target")

baseline_bin="$run/base-target/release/kiloman"
candidate_bin="$run/candidate-target/release/kiloman"

require_evalfile_option() {
    local engine=$1 side=$2 uci
    uci=$(printf 'uci\nquit\n' | "$engine")
    if ! grep -qi '^option name EvalFile type ' <<< "$uci"; then
        fail "$side engine does not advertise the UCI EvalFile option"
    fi
}

if [[ -n $candidate_evalfile ]]; then
    require_evalfile_option "$candidate_bin" Candidate
    match_options+=(--candidate-evalfile "$candidate_evalfile")
fi
if [[ -n $baseline_evalfile ]]; then
    require_evalfile_option "$baseline_bin" Baseline
    match_options+=(--baseline-evalfile "$baseline_evalfile")
fi
if [[ -n $engine_threads ]]; then
    match_options+=(--engine-threads "$engine_threads")
fi
if [[ -z $openings ]]; then
    openings="$run/openings.fen"
    "$fastothello" book --depth 8 --count 100 --balance 2 \
        --seed 20261210 --output "$openings" >&2
fi

exec "$fastothello" sprt \
    --candidate "$candidate_bin" --baseline "$baseline_bin" \
    "${match_options[@]}" \
    --hash "$hash_mib" --threads "$threads" --games "$games" \
    "$limit_flag" "$limit_value" --openings "$openings" \
    --games-file "$run/games.jsonl"

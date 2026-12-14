#!/usr/bin/env bash
# serve/race_ctl.sh — Portable sFNX Pascal GP102 Race server profile switcher.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -x "${REPO}/.venv/bin/python" ]; then
    PY="${REPO}/.venv/bin/python"
else
    PY="$(command -v python3)"
fi

HOST="127.0.0.1"
PORT="8099"
ACTION=""
PROFILE=""

usage() {
    cat <<'EOF'
Usage: serve/race_ctl.sh [--host HOST] [--port PORT] <--switch PROFILE | --stop | --status>

Profiles:
  p6000-vision-gpu   2x 24GB P6000/P40 · Q4_K + DFlash2 + GPU Vision (131K)
  p6000-vision-cpu   2x 24GB P6000/P40 · Q4_K + DFlash2 + CPU Vision (0 VRAM, 131K)
  p6000-text         2x 24GB P6000/P40 · Q4_K + DFlash2 Text Only (131K)
  1080ti-vision-cpu  2x 1080 Ti 11GB   · Q4_K + Arena + CPU Vision (0 VRAM, 32K)
  1080ti-vision-gpu  2x 1080 Ti 11GB   · Q4_K + Arena + GPU Vision (32K)
  1080ti-text        2x 1080 Ti 11GB   · Q4_K + Arena Text Only (32K)
EOF
}

profile_to_config() {
    case "$1" in
        p6000-vision-gpu)  echo "serve/sfnx-qwen4-35b-q4k-vision-race-2gpu.json" ;;
        p6000-vision-cpu)  echo "serve/sfnx-qwen4-35b-q4k-vision-cpu-race-2gpu.json" ;;
        p6000-text)        echo "serve/sfnx-qwen4-35b-q4k-race-2gpu.json" ;;
        1080ti-vision-cpu) echo "serve/sfnx-qwen4-35b-q4k-vision-cpu-2x1080ti.json" ;;
        1080ti-vision-gpu) echo "serve/sfnx-qwen4-35b-q4k-vision-gpu-2x1080ti.json" ;;
        1080ti-text)       echo "serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json" ;;
        *) return 1 ;;
    esac
}

while [ $# -gt 0 ]; do
    case "$1" in
        --host)
            [ $# -ge 2 ] || { echo "--host requires a value" >&2; exit 2; }
            HOST="$2"; shift 2 ;;
        --port)
            [ $# -ge 2 ] || { echo "--port requires a value" >&2; exit 2; }
            PORT="$2"; shift 2 ;;
        --switch)
            [ $# -ge 2 ] || { echo "--switch requires a profile ID" >&2; exit 2; }
            ACTION="switch"; PROFILE="$2"; shift 2 ;;
        --stop)
            ACTION="stop"; shift ;;
        --status)
            ACTION="status"; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

[ -n "$ACTION" ] || { usage >&2; exit 2; }

PIDFILE="/tmp/sfnx-race-${PORT}.pid"
LOGFILE="/tmp/sfnx-race-${PORT}.log"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

stop_pid_tree() {
    local pid="$1"
    [ -n "$pid" ] || return 0
    kill -0 "$pid" 2>/dev/null || return 0
    local children
    children="$(pgrep -P "$pid" 2>/dev/null || true)"
    for cpid in $children; do
        kill -TERM "$cpid" 2>/dev/null || true
    done
    kill -TERM "$pid" 2>/dev/null || true
}

stop_server() {
    local pids=""
    if [ -f "$PIDFILE" ]; then
        local fpid
        fpid="$(cat "$PIDFILE" 2>/dev/null || true)"
        [ -n "$fpid" ] && pids="$fpid"
    fi
    local matched
    matched="$(pgrep -f "front\\.server.*--port[= ]${PORT}(\$| )" 2>/dev/null || true)"
    for mpid in $matched; do
        pids="${pids} ${mpid}"
    done
    local uniq_pids
    uniq_pids="$(printf '%s\n' $pids | awk 'NF && !seen[$0]++')"

    for pid in $uniq_pids; do
        stop_pid_tree "$pid"
    done

    for _ in $(seq 1 32); do
        local alive=0
        for pid in $uniq_pids; do
            if kill -0 "$pid" 2>/dev/null; then
                alive=1
                break
            fi
        done
        [ "$alive" -eq 0 ] && break
        sleep 0.25
    done

    for pid in $uniq_pids; do
        if kill -0 "$pid" 2>/dev/null; then
            local children
            children="$(pgrep -P "$pid" 2>/dev/null || true)"
            for cpid in $children; do
                kill -KILL "$cpid" 2>/dev/null || true
            done
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
    rm -f "$PIDFILE"
}

case "$ACTION" in
    stop)
        stop_server
        ;;
    status)
        "$PY" - "$HOST" "$PORT" <<'PY'
import sys, urllib.request
host, port = sys.argv[1], sys.argv[2]
print(urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2).read().decode())
PY
        ;;
    switch)
        CFG="$(profile_to_config "$PROFILE")" || {
            echo "Unknown profile: $PROFILE" >&2
            exit 2
        }
        [ -f "${REPO}/${CFG}" ] || {
            echo "Missing config: ${REPO}/${CFG}" >&2
            exit 1
        }
        stop_server
        cd "$REPO"
        nohup setsid "$PY" -m front.server \
            --engine sfnx \
            --config "$CFG" \
            --host "$HOST" \
            --port "$PORT" >"$LOGFILE" 2>&1 < /dev/null &
        echo $! > "$PIDFILE"
        ;;
esac

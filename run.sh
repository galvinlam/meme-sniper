#!/usr/bin/env bash
# meme-hunter process manager
# Usage: ./run.sh [start|stop|restart|status|logs]
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="$PROJECT_DIR/.meme-hunter.pid"
LOGFILE="$PROJECT_DIR/logs/meme-hunter.log"
PYTHON="${PYTHON:-python3}"
VENV="$PROJECT_DIR/.venv"

# Use venv python if available
if [[ -f "$VENV/bin/python3" ]]; then
    PYTHON="$VENV/bin/python3"
fi

mkdir -p "$PROJECT_DIR/logs"

# ---------------------------------------------------------------------------
_is_running() {
    if [[ ! -f "$PIDFILE" ]]; then return 1; fi
    local pid
    pid=$(cat "$PIDFILE" 2>/dev/null) || return 1
    # Verify PID belongs to our process group leader (not reused)
    if kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q -- "-m src.main"; then
        return 0
    fi
    return 1
}

_get_pid() {
    cat "$PIDFILE" 2>/dev/null || echo ""
}

# Stop any lingering meme-hunter Docker container (avoid port/resource conflicts)
_kill_docker() {
    if docker ps --format '{{.Names}}' 2>/dev/null | grep -q "^meme-hunter$"; then
        echo "[meme-hunter] stopping Docker container 'meme-hunter'..."
        docker stop meme-hunter 2>/dev/null || true
        docker rm meme-hunter 2>/dev/null || true
    fi
}

# Kill any orphaned src.main process groups not tracked by our pidfile
_kill_orphans() {
    local our_pid
    our_pid=$(_get_pid)
    while IFS= read -r pid; do
        if [[ -n "$pid" && "$pid" != "$our_pid" ]]; then
            # Skip Docker-namespaced processes (can't kill them directly)
            if grep -q "docker" "/proc/$pid/cgroup" 2>/dev/null; then
                continue
            fi
            local pgid
            pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ') || pgid=""
            if [[ -n "$pgid" ]]; then
                echo "[meme-hunter] killing orphaned process group $pgid"
                kill -TERM -- "-$pgid" 2>/dev/null || true
                sleep 1
                kill -KILL -- "-$pgid" 2>/dev/null || true
            else
                echo "[meme-hunter] killing orphaned process $pid"
                kill -TERM "$pid" 2>/dev/null || true
                sleep 1
                kill -KILL "$pid" 2>/dev/null || true
            fi
        fi
    done < <(pgrep -f "python.*-m src\.main" 2>/dev/null || true)
}

# ---------------------------------------------------------------------------
cmd_status() {
    if _is_running; then
        echo "[meme-hunter] RUNNING  pid=$(_get_pid)"
        echo "[meme-hunter] log → $LOGFILE"
    else
        echo "[meme-hunter] STOPPED"
        [[ -f "$PIDFILE" ]] && rm -f "$PIDFILE"
    fi
    # Warn about any orphans
    local orphan_count
    orphan_count=$(pgrep -c -f "python.*-m src\.main" 2>/dev/null || true)
    if [[ "$orphan_count" -gt 1 ]]; then
        echo "[meme-hunter] WARNING: $orphan_count python src.main processes found (run stop first)"
    fi
}

cmd_start() {
    if _is_running; then
        echo "[meme-hunter] Already running (pid=$(_get_pid)). Use restart."
        exit 0
    fi

    # Kill any Docker containers and orphans from previous runs
    _kill_docker
    _kill_orphans

    cd "$PROJECT_DIR"
    [[ -f ".env" ]] && set -a && source .env && set +a

    echo "[meme-hunter] Starting..."
    # Start in a dedicated session so stop/restart can target the whole process group.
    nohup setsid "$PYTHON" -m src.main >> "$LOGFILE" 2>&1 &
    local pid=$!
    echo "$pid" > "$PIDFILE"

    # Verify it actually started
    sleep 1
    if kill -0 "$pid" 2>/dev/null; then
        echo "[meme-hunter] Started  pid=$pid"
        echo "[meme-hunter] Logs: tail -f $LOGFILE"
    else
        echo "[meme-hunter] FAILED to start — check $LOGFILE"
        rm -f "$PIDFILE"
        exit 1
    fi
}

cmd_stop() {
    if ! _is_running; then
        echo "[meme-hunter] Not running."
        # Still kill any orphans
        _kill_orphans
        [[ -f "$PIDFILE" ]] && rm -f "$PIDFILE"
        return 0
    fi

    local pid
    pid=$(_get_pid)
    echo "[meme-hunter] Stopping process group led by pid=$pid (SIGTERM)..."
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true

    # Wait up to 10s for clean shutdown
    local i=0
    while kill -0 "$pid" 2>/dev/null; do
        sleep 1
        (( ++i ))
        if [[ "$i" -ge 10 ]]; then
            echo "[meme-hunter] Still running after 10s — sending SIGKILL to process group"
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
            break
        fi
    done

    rm -f "$PIDFILE"
    _kill_docker
    _kill_orphans
    echo "[meme-hunter] Stopped."
}

cmd_restart() {
    cmd_stop || true   # don't let stop's non-zero exit abort the script
    sleep 1
    cmd_start
}

cmd_logs() {
    if [[ ! -f "$LOGFILE" ]]; then
        echo "[meme-hunter] No log file yet."
        exit 0
    fi
    exec tail -f "$LOGFILE"
}

# ---------------------------------------------------------------------------
case "${1:-status}" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_restart ;;
    status)  cmd_status ;;
    logs)    cmd_logs ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs}"
        exit 1
        ;;
esac

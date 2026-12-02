#!/usr/bin/env bash
# Launch the chess play GUI locally or on a lab machine (see --help).
set -euo pipefail

usage() {
cat <<'USAGE'
Usage: bash gui/play.sh [HOST] [--port 8435] [--device cpu|cuda] [--run final] [--repo DIR] [--jump GATEWAY] [--stop]

  HOST omitted, "local", or this machine's short hostname:
      run the server here in the foreground (device: cuda if nvidia-smi works, else cpu),
      print the URL, and open a browser if possible. With VS Code Remote-SSH, the port is
      forwarded automatically from its terminal (see the Ports tab).
  Another HOST (a lab machine):
      over ssh, start the server in a detached tmux session "cs435-play" (if the port is not already
      served), wait until it answers, then open an ssh tunnel in the foreground and print
      http://localhost:PORT. Ctrl-C closes the tunnel; the server keeps running until
      "ssh HOST tmux kill-session -t cs435-play" (or run this script again with --stop).
      Works from a laptop too: it only needs ssh to HOST. If HOST is behind a gateway, use
      --jump GATEWAY (ssh -J) or a ProxyJump entry in ~/.ssh/config.

Options:
  --port N      port on the server and the tunnel (default 8435)
  --device D    cpu or cuda (default: cuda if available on the server machine, else cpu)
  --run NAME    run to play against (default final)
  --repo DIR    repo directory on HOST (default $HOME/CS435/Chess-Engine-Analysis)
  --jump HOST   ssh jump host (adds -J)
  --stop        stop the remote server on HOST and exit
USAGE
}

HOST=""; PORT=8435; DEVICE=""; RUN=final; REPO='$HOME/CS435/Chess-Engine-Analysis'; JUMP=""; STOP=0
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --port) PORT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --jump) JUMP="$2"; shift 2 ;;
    --stop) STOP=1; shift ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) HOST="$1"; shift ;;
  esac
done

PY='env PYTHONPATH=$HOME/.local/lib/python3.13/site-packages /usr/local/python-env/py313/bin/python3'
URL="http://localhost:$PORT"
open_browser() {
  if [ -n "${DISPLAY:-}" ] && command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then open "$URL" >/dev/null 2>&1 || true; fi
}
SSH=(ssh); [ -n "$JUMP" ] && SSH+=(-J "$JUMP")

if [ -z "$HOST" ] || [ "$HOST" = local ] || [ "$HOST" = "$(hostname -s)" ]; then
  if [ "$STOP" = 1 ]; then echo "--stop applies to a remote HOST only" >&2; exit 2; fi
  if [ -z "$DEVICE" ]; then
    if nvidia-smi >/dev/null 2>&1; then DEVICE=cuda; else DEVICE=cpu; fi
  fi
  cd "$(dirname "$0")/.."
  echo "Serving on $URL (device $DEVICE). With VS Code Remote-SSH the port is forwarded automatically (Ports tab)."
  open_browser
  eval "exec $PY -m gui.play_server --port $PORT --device $DEVICE --run $RUN"
fi

if [ "$STOP" = 1 ]; then
  "${SSH[@]}" "$HOST" tmux kill-session -t cs435-play && echo "stopped cs435-play on $HOST"
  exit 0
fi

DEV_ARG=""; [ -n "$DEVICE" ] && DEV_ARG="--device $DEVICE" || DEV_ARG='--device $(nvidia-smi >/dev/null 2>&1 && echo cuda || echo cpu)'
"${SSH[@]}" "$HOST" bash -s <<REMOTE
set -eu
if ! curl -s -o /dev/null http://127.0.0.1:$PORT/api/opponents; then
  tmux kill-session -t cs435-play 2>/dev/null || true
  tmux new-session -d -s cs435-play "cd $REPO && nice -n 10 $PY -m gui.play_server --port $PORT $DEV_ARG --run $RUN 2>&1 | tee /tmp/cs435-play-$PORT.log"
fi
for i in \$(seq 1 30); do
  curl -s -o /dev/null http://127.0.0.1:$PORT/api/opponents && exit 0
  sleep 1
done
echo "server did not answer within 30 s; see /tmp/cs435-play-$PORT.log on $HOST" >&2
exit 1
REMOTE

echo "Server is up on $HOST. Tunnel: $URL  (Ctrl-C closes the tunnel only)"
echo "Stop the server later with: ssh $HOST tmux kill-session -t cs435-play"
open_browser
exec "${SSH[@]}" -N -L "$PORT:localhost:$PORT" "$HOST"

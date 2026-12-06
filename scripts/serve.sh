#!/usr/bin/env bash
# Run the API and UI on this server inside a detached `screen` session.
#   scripts/serve.sh start | stop | status | logs
# Both listen on 127.0.0.1 only. Reach them from your laptop with SSH port forwarding:
#   ssh -L 8601:127.0.0.1:8601 -L 8600:127.0.0.1:8600 <user>@<server>
set -euo pipefail
cd "$(dirname "$0")/.."
API_PORT="${API_PORT:-8600}"
UI_PORT="${UI_PORT:-8601}"
SESSION=rag-practice
mkdir -p data/logs

case "${1:-status}" in
  start)
    if screen -list | grep -q "\.${SESSION}\b"; then echo "already running"; exit 0; fi
    screen -dmS "$SESSION" bash -c "
      .venv/bin/uvicorn app.api:app --host 127.0.0.1 --port $API_PORT > data/logs/api.log 2>&1 &
      API_URL=http://127.0.0.1:$API_PORT .venv/bin/streamlit run ui/streamlit_app.py \
        --server.address 127.0.0.1 --server.port $UI_PORT --server.headless true \
        --browser.gatherUsageStats false > data/logs/ui.log 2>&1"
    echo "started: API http://127.0.0.1:$API_PORT/docs  UI http://127.0.0.1:$UI_PORT"
    ;;
  stop)
    screen -S "$SESSION" -X quit 2>/dev/null || true
    pkill -u "$(id -u)" -f "uvicorn app.api:app --host 127.0.0.1 --port $API_PORT" || true
    echo "stopped"
    ;;
  status)
    curl -s "http://127.0.0.1:$API_PORT/health" && echo || echo "API not responding"
    curl -s -o /dev/null -w "UI http %{http_code}\n" "http://127.0.0.1:$UI_PORT" || echo "UI not responding"
    ;;
  logs)
    tail -n 30 data/logs/api.log data/logs/ui.log
    ;;
  *) echo "usage: $0 start|stop|status|logs"; exit 1 ;;
esac

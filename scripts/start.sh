#!/usr/bin/env bash
# Container entry point (used by Docker and Hugging Face Spaces): API inside, UI on the public port.
set -euo pipefail
API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-7860}"
uvicorn app.api:app --host 127.0.0.1 --port "$API_PORT" &
export API_URL="http://127.0.0.1:${API_PORT}"
exec streamlit run ui/streamlit_app.py --server.address 0.0.0.0 --server.port "$UI_PORT" \
  --server.headless true --browser.gatherUsageStats false \
  --server.enableXsrfProtection false --server.enableCORS false

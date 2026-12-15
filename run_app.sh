#!/usr/bin/env bash
########################################################################################################################
#                                                     Start Ancora                                                     #
# ==================================================================================================================== #
#                               ./run_app.sh opens http://localhost:8742 in the browser                                #
#                            Options: PORT=9000 ./run_app.sh, or NO_BROWSER=1 ./run_app.sh                             #
########################################################################################################################
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
source env.sh
PORT="${PORT:-8742}"
if [ -z "$NO_BROWSER" ]; then
  # WSL: open the URL in the Windows browser; on plain Linux try xdg-open.
  ( sleep 3; if command -v explorer.exe >/dev/null; then explorer.exe "http://localhost:$PORT"
             elif command -v xdg-open >/dev/null; then xdg-open "http://localhost:$PORT"; fi ) >/dev/null 2>&1 &
fi
exec python -m ancora.app.server --port "$PORT"

#!/usr/bin/env bash
# Start the RTV live try-on server in the `rtv` conda env.
# Options are passed through to live_server.py, e.g.:
#   ./start_live.sh                         # http://127.0.0.1:8765 (open it through an SSH tunnel)
#   ./start_live.sh --host 0.0.0.0 --https  # https://<server-ip>:8765 on your network
set -euo pipefail
cd "$(dirname "$0")"
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate rtv
# CPU threads per library (OpenMP): the server's stages run side by side, and with one thread per core (32) they got in
# each other's way: key 8 gave 18 frames/s instead of 21.5 (2026-12-04; 4 threads: 21.8, 16: 20.5, key 7 the same)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# RTV_LIVE_SERVER=live_server_workers.py selects the two-worker variant (see LIVE.md).
exec python -u "${RTV_LIVE_SERVER:-live_server.py}" "$@"

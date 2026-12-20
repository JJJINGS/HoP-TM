#!/usr/bin/env bash
set -euo pipefail

# Launch all 12 MedMNIST 224x224 experiments across 2 Ascend NPUs in detached sessions
# (safe to close VS Code / disconnect SSH).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/results"

# Check if already running
for c in 0 1; do
    pid_file="${ROOT_DIR}/logs/card${c}.pid"
    if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
        echo "[WARN] Card ${c} worker is already running (PID $(cat "${pid_file}")). Stop it first if you want to restart."
        exit 1
    fi
done

# Card 0: BloodMnist (small) + PathMnist (large, 3-ch) -> 6 experiments
setsid nohup bash "${ROOT_DIR}/scripts/run_card_worker.sh" 0 BloodMnist PathMnist \
    > "${ROOT_DIR}/logs/card0.log" 2>&1 < /dev/null &
echo $! > "${ROOT_DIR}/logs/card0.pid"

# Card 1: OrganAMnist (medium, 1-ch) + OCTMnist (large, 1-ch) -> 6 experiments
setsid nohup bash "${ROOT_DIR}/scripts/run_card_worker.sh" 1 OrganAMnist OCTMnist \
    > "${ROOT_DIR}/logs/card1.log" 2>&1 < /dev/null &
echo $! > "${ROOT_DIR}/logs/card1.pid"

echo "Launched dual-NPU HoP-TM 224x224 pipeline (12 experiments):"
echo "  Card 0 (npu:0 -> BloodMnist, PathMnist):  PID $(cat "${ROOT_DIR}/logs/card0.pid") | log: ${ROOT_DIR}/logs/card0.log"
echo "  Card 1 (npu:1 -> OrganAMnist, OCTMnist):  PID $(cat "${ROOT_DIR}/logs/card1.pid") | log: ${ROOT_DIR}/logs/card1.log"
echo ""
echo "Monitor commands:"
echo "  tail -f ${ROOT_DIR}/logs/card0.log"
echo "  tail -f ${ROOT_DIR}/logs/card1.log"
echo "  cat ${ROOT_DIR}/results/summary.md"
echo "  npu-smi info"

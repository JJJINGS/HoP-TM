#!/usr/bin/env bash
set -u

# Thread-safe GitHub sync helper (uses flock so dual-NPU workers never collide).
# Never exits non-zero on push failure so training is NEVER interrupted if proxy/auth is temporarily down.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_FILE="/tmp/hoptm_git_sync.lock"
COMMIT_MSG="${1:-Update experiment results}"
PROXY_URL="${GIT_PROXY_URL:-http://127.0.0.1:7890}"

(
    flock -w 180 200 || { echo "[sync] Could not acquire git lock, skipping push for now."; exit 0; }
    cd "${ROOT_DIR}" || exit 0

    python scripts/update_summary.py || true

    git add results/ || true
    if ! git diff --cached --quiet; then
        git commit -m "${COMMIT_MSG}" || true
    else
        echo "[sync] No new staged changes in results/."
    fi

    # Push non-interactively; if credentials or proxy aren't available yet, keep local commit and continue training.
    if https_proxy="${PROXY_URL}" http_proxy="${PROXY_URL}" GIT_ASKPASS= GIT_TERMINAL_PROMPT=0 \
        git pull --rebase --autostash origin HEAD >/dev/null 2>&1; then
        if https_proxy="${PROXY_URL}" http_proxy="${PROXY_URL}" GIT_ASKPASS= GIT_TERMINAL_PROMPT=0 \
            git push origin HEAD; then
            echo "[sync] Successfully pushed to GitHub: ${COMMIT_MSG}"
        else
            echo "[sync][WARN] git push failed (credentials/proxy missing?); local commit preserved, continuing training."
        fi
    else
        if https_proxy="${PROXY_URL}" http_proxy="${PROXY_URL}" GIT_ASKPASS= GIT_TERMINAL_PROMPT=0 \
            git push origin HEAD; then
            echo "[sync] Successfully pushed to GitHub: ${COMMIT_MSG}"
        else
            echo "[sync][WARN] git pull/push failed (credentials/proxy missing?); local commit preserved, continuing training."
        fi
    fi
) 200>"${LOCK_FILE}"
exit 0

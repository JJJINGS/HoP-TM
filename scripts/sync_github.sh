#!/usr/bin/env bash
set -u

# Thread-safe GitHub sync helper (uses flock so dual-NPU workers never collide).
# Automatically falls back to direct (no-proxy) GitHub connection when the SSH-forwarded
# local proxy (127.0.0.1:7890) is closed (e.g. after closing VS Code or shutting down laptop).
# Never exits non-zero so training is NEVER interrupted.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_FILE="/tmp/hoptm_git_sync.lock"
COMMIT_MSG="${1:-Update experiment results}"
RESULTS_SUBDIR="${RESULTS_SUBDIR:-results_conv4_noaug}"
PROXY_URL="${GIT_PROXY_URL:-http://127.0.0.1:7890}"

run_git_net() {
    # 1) Try via proxy if 127.0.0.1:7890 is listening
    if bash -c "exec 3<>/dev/tcp/127.0.0.1/7890" 2>/dev/null; then
        if https_proxy="${PROXY_URL}" http_proxy="${PROXY_URL}" HTTPS_PROXY="${PROXY_URL}" HTTP_PROXY="${PROXY_URL}" \
            GIT_ASKPASS= GIT_TERMINAL_PROMPT=0 git "$@"; then
            return 0
        fi
    fi
    # 2) Fallback: direct connection (no proxy) with up to 3 attempts
    for attempt in 1 2 3; do
        if env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY \
            GIT_ASKPASS= GIT_TERMINAL_PROMPT=0 git "$@"; then
            return 0
        fi
        sleep $((attempt * 5))
    done
    return 1
}

(
    flock -w 180 200 || { echo "[sync] Could not acquire git lock, skipping push for now."; exit 0; }
    cd "${ROOT_DIR}" || exit 0

    RESULTS_SUBDIR="${RESULTS_SUBDIR}" python scripts/update_summary.py || true

    git add "${RESULTS_SUBDIR}/" || true
    if ! git diff --cached --quiet; then
        git commit -m "${COMMIT_MSG}" || true
    else
        echo "[sync] No new staged changes in ${RESULTS_SUBDIR}/."
    fi

    run_git_net pull --rebase --autostash origin HEAD >/dev/null 2>&1 || true
    if run_git_net push origin HEAD; then
        echo "[sync] Successfully pushed to GitHub: ${COMMIT_MSG}"
    else
        echo "[sync][WARN] git push failed; local commit preserved, continuing training."
    fi
) 200>"${LOCK_FILE}"
exit 0

#!/usr/bin/env bash
set -euo pipefail

# Single-card sequential worker for HoP-TM 224x224 experiments.
# Usage: bash scripts/run_card_worker.sh <device_id> <Dataset1> [Dataset2 ...]

if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/run_card_worker.sh <device_id> <Dataset1> [Dataset2 ...]"
    exit 1
fi

DEV="$1"
shift
DATASETS=("$@")

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_PATH="${DATA_PATH:-/home/ma-user/modelarts/user-job-dir/test/datasets/medmnist_224}"
MODEL="${MODEL:-ConvNetD6}"
NUM_EXPERTS="${NUM_EXPERTS:-10}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-10}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
BATCH_TRAIN="${BATCH_TRAIN:-64}"
LR_TEACHER="${LR_TEACHER:-0.01}"
EVAL_EPOCHS="${EVAL_EPOCHS:-300}"
NUM_EVAL="${NUM_EVAL:-5}"
IPCS=(1 5 10)

mkdir -p "${ROOT_DIR}/results"

echo "============================================================"
echo "[Worker npu:${DEV}] Started at $(date '+%F %T')"
echo "[Worker npu:${DEV}] Datasets: ${DATASETS[*]}"
echo "[Worker npu:${DEV}] Buffer: experts=${NUM_EXPERTS}, epochs=${TRAIN_EPOCHS}"
echo "============================================================"

for ds in "${DATASETS[@]}"; do
    buf_file="${ROOT_DIR}/buffer/buffers/${ds}_NO_ZCA/${MODEL}/replay_buffer_0.pt"
    if [[ -f "${buf_file}" ]]; then
        echo "[Worker npu:${DEV}] [SKIP BUFFER] ${buf_file} already exists."
    else
        echo "[Worker npu:${DEV}] [BUFFER] Starting ${ds} at $(date '+%F %T')"
        (
            cd "${ROOT_DIR}/buffer"
            python -u buffer_FTD.py \
                --dataset "${ds}" \
                --model "${MODEL}" \
                --data_path "${DATA_PATH}" \
                --num_experts "${NUM_EXPERTS}" \
                --train_epochs "${TRAIN_EPOCHS}" \
                --save_interval "${SAVE_INTERVAL}" \
                --batch_train "${BATCH_TRAIN}" \
                --lr_teacher "${LR_TEACHER}" \
                --device "${DEV}"
        )
        echo "[Worker npu:${DEV}] [BUFFER] Finished ${ds} at $(date '+%F %T')"
    fi

    for ipc in "${IPCS[@]}"; do
        res_json="${ROOT_DIR}/results/${ds}_IPC${ipc}.json"
        if [[ -f "${res_json}" ]]; then
            echo "[Worker npu:${DEV}] [SKIP EXP] ${ds} IPC=${ipc} (${res_json} already exists)."
            continue
        fi

        cfg="${ROOT_DIR}/exp_configs/${ds}/ConvIN_224/IPC${ipc}_high_order.yaml"
        run_dir="${ROOT_DIR}/distill/logged_files/${ds}/IPC${ipc}_${MODEL}_224"

        echo "[Worker npu:${DEV}] [DISTILL] ${ds} IPC=${ipc} started at $(date '+%F %T')"
        t0=$(date +%s)
        (
            cd "${ROOT_DIR}/distill"
            python -u distill_high_order_spl.py \
                --cfg "${cfg}" \
                --data_path "${DATA_PATH}" \
                --device "${DEV}"
        )
        t1=$(date +%s)
        distill_min=$(python -c "print(round((${t1} - ${t0}) / 60.0, 2))")
        echo "[Worker npu:${DEV}] [DISTILL] ${ds} IPC=${ipc} finished in ${distill_min} min"

        echo "[Worker npu:${DEV}] [EVAL] ${ds} IPC=${ipc} started at $(date '+%F %T')"
        (
            cd "${ROOT_DIR}/distill"
            python -u evaluation.py \
                --dataset "${ds}" \
                --model "${MODEL}" \
                --ipc "${ipc}" \
                --num_eval "${NUM_EVAL}" \
                --epoch_eval_train "${EVAL_EPOCHS}" \
                --data_path "${DATA_PATH}" \
                --data_dir "${run_dir}/images_best.pt" \
                --label_dir "${run_dir}/labels_best.pt" \
                --lr_dir "${run_dir}/lr_best.pt" \
                --save_result_json "${res_json}" \
                --device "${DEV}"
        )

        # Attach distill_minutes to the saved JSON
        python - <<EOF
import json
p = "${res_json}"
with open(p, "r", encoding="utf-8") as f:
    d = json.load(f)
d["distill_minutes"] = ${distill_min}
with open(p, "w", encoding="utf-8") as f:
    json.dump(d, f, indent=2, ensure_ascii=False)
EOF

        # Format commit message with exact mean ± std and sync to GitHub safely
        msg=$(python - <<EOF
import json
with open("${res_json}", "r", encoding="utf-8") as f:
    d = json.load(f)
print(f"Results: {d['dataset']} IPC={d['ipc']} (224x224) -> {d['acc_test_mean']*100:.2f}% +- {d['acc_test_std']*100:.2f}%")
EOF
)
        bash "${ROOT_DIR}/scripts/sync_github.sh" "${msg}"
    done
done

echo "============================================================"
echo "[Worker npu:${DEV}] ALL ASSIGNED EXPERIMENTS COMPLETED at $(date '+%F %T')"
echo "============================================================"

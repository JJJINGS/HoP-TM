#!/usr/bin/env bash
set -euo pipefail

# HoP-TM 224x224 MedMNIST 12-experiment runner (4 datasets x IPC 1/5/10)
# Usage:
#   bash run_medmnist224.sh buffer [Dataset] [Device]
#   bash run_medmnist224.sh distill [Dataset] [IPC] [Device]
#   bash run_medmnist224.sh eval [Dataset] [IPC] [Device]
#   bash run_medmnist224.sh all [Device]
#
# Examples:
#   bash run_medmnist224.sh buffer BloodMnist 0
#   bash run_medmnist224.sh distill BloodMnist 1 0
#   bash run_medmnist224.sh eval BloodMnist 1 0
#   NUM_EXPERTS=20 TRAIN_EPOCHS=20 bash run_medmnist224.sh all 0

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_PATH="${DATA_PATH:-/home/ma-user/modelarts/user-job-dir/test/datasets/medmnist_224}"
MODEL="${MODEL:-ConvNetD6}"
NUM_EXPERTS="${NUM_EXPERTS:-20}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-20}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
BATCH_TRAIN="${BATCH_TRAIN:-64}"
LR_TEACHER="${LR_TEACHER:-0.01}"

DATASETS=(BloodMnist OrganAMnist OCTMnist PathMnist)
IPCS=(1 5 10)

run_buffer() {
    local ds="$1"
    local dev="${2:-0}"
    echo ">>> [BUFFER] dataset=${ds} model=${MODEL} device=${dev} experts=${NUM_EXPERTS} epochs=${TRAIN_EPOCHS}"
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
            --device "${dev}"
    )
}

run_distill() {
    local ds="$1"
    local ipc="$2"
    local dev="${3:-0}"
    local cfg="${ROOT_DIR}/exp_configs/${ds}/ConvIN_224/IPC${ipc}_high_order.yaml"
    echo ">>> [DISTILL] dataset=${ds} ipc=${ipc} cfg=${cfg} device=${dev}"
    (
        cd "${ROOT_DIR}/distill"
        python -u distill_high_order_spl.py \
            --cfg "${cfg}" \
            --data_path "${DATA_PATH}" \
            --device "${dev}"
    )
}

run_eval() {
    local ds="$1"
    local ipc="$2"
    local dev="${3:-0}"
    local run_dir="${ROOT_DIR}/distill/logged_files/${ds}/IPC${ipc}_${MODEL}_224"
    echo ">>> [EVAL] dataset=${ds} ipc=${ipc} dir=${run_dir} device=${dev}"
    (
        cd "${ROOT_DIR}/distill"
        python -u evaluation.py \
            --dataset "${ds}" \
            --model "${MODEL}" \
            --data_path "${DATA_PATH}" \
            --data_dir "${run_dir}/images_best.pt" \
            --label_dir "${run_dir}/labels_best.pt" \
            --lr_dir "${run_dir}/lr_best.pt" \
            --device "${dev}"
    )
}

MODE="${1:-help}"
case "${MODE}" in
    buffer)
        if [[ -n "${2:-}" ]]; then
            run_buffer "$2" "${3:-0}"
        else
            for ds in "${DATASETS[@]}"; do
                run_buffer "${ds}" "${3:-0}"
            done
        fi
        ;;
    distill)
        if [[ -n "${2:-}" && -n "${3:-}" ]]; then
            run_distill "$2" "$3" "${4:-0}"
        elif [[ -n "${2:-}" ]]; then
            for ipc in "${IPCS[@]}"; do
                run_distill "$2" "${ipc}" "${4:-0}"
            done
        else
            for ds in "${DATASETS[@]}"; do
                for ipc in "${IPCS[@]}"; do
                    run_distill "${ds}" "${ipc}" "${4:-0}"
                done
            done
        fi
        ;;
    eval)
        if [[ -n "${2:-}" && -n "${3:-}" ]]; then
            run_eval "$2" "$3" "${4:-0}"
        else
            for ds in "${DATASETS[@]}"; do
                for ipc in "${IPCS[@]}"; do
                    run_eval "${ds}" "${ipc}" "${4:-0}"
                done
            done
        fi
        ;;
    all)
        DEV="${2:-0}"
        for ds in "${DATASETS[@]}"; do
            run_buffer "${ds}" "${DEV}"
            for ipc in "${IPCS[@]}"; do
                run_distill "${ds}" "${ipc}" "${DEV}"
                run_eval "${ds}" "${ipc}" "${DEV}"
            done
        done
        ;;
    *)
        echo "Usage:"
        echo "  bash run_medmnist224.sh buffer [Dataset] [Device]"
        echo "  bash run_medmnist224.sh distill [Dataset] [IPC] [Device]"
        echo "  bash run_medmnist224.sh eval [Dataset] [IPC] [Device]"
        echo "  bash run_medmnist224.sh all [Device]"
        ;;
esac

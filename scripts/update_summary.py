import glob
import json
import os
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_SUBDIR = os.environ.get("RESULTS_SUBDIR", "results_conv4_noaug")
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(ROOT_DIR, RESULTS_SUBDIR))
SUMMARY_PATH = os.path.join(RESULTS_DIR, "summary.md")

DATASETS = ["BloodMnist", "OrganAMnist", "OCTMnist", "PathMnist"]
IPCS = [1, 5, 10]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    found = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            ds = data.get("dataset")
            ipc = int(data.get("ipc", -1))
            if ds and ipc > 0:
                found[(ds, ipc)] = data
        except Exception:
            continue

    done_count = sum(1 for ds in DATASETS for ipc in IPCS if (ds, ipc) in found)
    model_name = next((d.get("model", "BaselineConvNet4") for d in found.values()), "BaselineConvNet4")
    lines = [
        "# HoP-TM MedMNIST 224×224 实验结果汇总（对齐版）",
        "",
        f"- **完成进度**：`{done_count} / {len(DATASETS) * len(IPCS)}` 组",
        f"- **最后更新时间**：`{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}`",
        f"- **模型**：`{model_name}`（对齐 `models/convnet.py`: depth=4, width=128→1024, BatchNorm, 7×7 stem + GAP, 224×224）",
        "- **协议**：无数据增强（`dsa=False, no_aug=True, zca=False`），`AdamW(lr=0.001)` + `MultiStepLR([200,400,600,800], γ=0.5)`，1000 epochs 每 100 epoch 评测取 Best，重复 5 次取 `mean ± std`",
        "",
        "| Dataset | IPC | Status | Best Test Acc (Mean ± Std) | Last Test Acc (Mean ± Std) | Distill Time | Finished At |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for ds in DATASETS:
        for ipc in IPCS:
            item = found.get((ds, ipc))
            if item:
                mean = item["acc_test_mean"] * 100.0
                std = item["acc_test_std"] * 100.0
                if "last_acc_test_mean" in item:
                    l_str = f"{item['last_acc_test_mean']*100.0:.2f}% ± {item['last_acc_test_std']*100.0:.2f}%"
                else:
                    l_str = "-"
                dt = item.get("distill_minutes")
                dt_str = f"{dt:.1f} min" if isinstance(dt, (int, float)) else "-"
                ts = item.get("timestamp", "-")
                lines.append(f"| {ds} | {ipc} | ✅ Done | **{mean:.2f}% ± {std:.2f}%** | {l_str} | {dt_str} | {ts} |")
            else:
                lines.append(f"| {ds} | {ipc} | ⏳ Pending | - | - | - | - |")

    lines.append("")
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[summary] Updated {SUMMARY_PATH} ({done_count}/12 done)")


if __name__ == "__main__":
    main()

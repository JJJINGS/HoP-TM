import glob
import json
import os
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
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
    lines = [
        "# HoP-TM MedMNIST 224×224 实验结果汇总",
        "",
        f"- **完成进度**：`{done_count} / {len(DATASETS) * len(IPCS)}` 组",
        f"- **最后更新时间**：`{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}`",
        "- **模型**：`ConvNetD6`（224×224），每组评估 5 次随机初始化取 `mean ± std`",
        "",
        "| Dataset | IPC | Status | Test Acc (Mean ± Std) | Distill Time | Finished At |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]

    for ds in DATASETS:
        for ipc in IPCS:
            item = found.get((ds, ipc))
            if item:
                mean = item["acc_test_mean"] * 100.0
                std = item["acc_test_std"] * 100.0
                dt = item.get("distill_minutes")
                dt_str = f"{dt:.1f} min" if isinstance(dt, (int, float)) else "-"
                ts = item.get("timestamp", "-")
                lines.append(f"| {ds} | {ipc} | ✅ Done | **{mean:.2f}% ± {std:.2f}%** | {dt_str} | {ts} |")
            else:
                lines.append(f"| {ds} | {ipc} | ⏳ Pending | - | - | - |")

    lines.append("")
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[summary] Updated {SUMMARY_PATH} ({done_count}/12 done)")


if __name__ == "__main__":
    main()

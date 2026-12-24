# HoP-TM MedMNIST 224×224 实验结果汇总（对齐版）

- **完成进度**：`11 / 12` 组
- **最后更新时间**：`2026-12-24 19:26:46`
- **模型**：`BaselineConvNet4`（对齐 `models/convnet.py`: depth=4, width=128→1024, BatchNorm, 7×7 stem + GAP, 224×224）
- **协议**：无数据增强（`dsa=False, no_aug=True, zca=False`），`AdamW(lr=0.001)` + `MultiStepLR([200,400,600,800], γ=0.5)`，1000 epochs 每 100 epoch 评测取 Best，重复 5 次取 `mean ± std`

| Dataset | IPC | Status | Best Test Acc (Mean ± Std) | Last Test Acc (Mean ± Std) | Distill Time | Finished At |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| BloodMnist | 1 | ✅ Done | **8.45% ± 2.64%** | 7.13% ± 0.00% | 66.3 min | 2026-12-24 02:21:10 |
| BloodMnist | 5 | ✅ Done | **17.19% ± 0.53%** | 11.28% ± 4.63% | 105.2 min | 2026-12-24 04:15:39 |
| BloodMnist | 10 | ✅ Done | **84.71% ± 0.62%** | 84.26% ± 1.03% | 126.2 min | 2026-12-24 06:35:07 |
| OrganAMnist | 1 | ✅ Done | **55.74% ± 0.81%** | 54.54% ± 0.96% | 93.1 min | 2026-12-24 04:19:00 |
| OrganAMnist | 5 | ✅ Done | **59.04% ± 1.42%** | 56.55% ± 2.94% | 95.4 min | 2026-12-24 06:08:06 |
| OrganAMnist | 10 | ✅ Done | **81.47% ± 0.54%** | 80.29% ± 1.46% | 176.8 min | 2026-12-24 09:24:08 |
| OCTMnist | 1 | ✅ Done | **25.00% ± 0.00%** | 25.00% ± 0.00% | 50.4 min | 2026-12-24 16:32:58 |
| OCTMnist | 5 | ✅ Done | **48.34% ± 0.68%** | 46.02% ± 1.26% | 81.9 min | 2026-12-24 17:58:17 |
| OCTMnist | 10 | ✅ Done | **52.00% ± 2.53%** | 48.54% ± 1.34% | 82.7 min | 2026-12-24 19:26:42 |
| PathMnist | 1 | ✅ Done | **43.50% ± 0.41%** | 43.26% ± 0.49% | 80.5 min | 2026-12-24 14:43:43 |
| PathMnist | 5 | ✅ Done | **64.85% ± 1.15%** | 62.91% ± 2.30% | 116.0 min | 2026-12-24 16:53:17 |
| PathMnist | 10 | ⏳ Pending | - | - | - | - |

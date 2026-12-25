# M3A 固定表示训练工程

> **2026-12-15 迁移与数据版本更新：** 项目目录已迁至 `D:\实验室\paper\paper_work`，Python 解释器已切换为 `D:\ProgramData\anaconda3\envs\unet\python.exe`（RTX 5080、torch 2.9.0+cu128）。`data.py` 默认 `LABELS` 已指向新版 `experiments/gold_v1_1_20261215/labels_train_val`（可通过环境变量 `POWERLINE_LABELS_DIR` 切换回旧版 `m2_goldv1_20261025_v3`），新版全量训练池清单见 `TRAIN_MASK_MANIFEST_V2`（`transmission_line_dataset_v1_20261024/exports/train_mask_manifest_v2_20261215/train_mask_rows_v2.json`，1,492 张全量可用、未覆盖原 Mask）。历史最终权重在 `gold v1.1` 上的重评见 `../experiments/eval_goldv1_1_20261215/gold_v1_1_重评报告.md`。

本工程已实现 RGB → ResNet18 多尺度特征 → 3 层 Transformer 解码器 → 物理实例与可见片段槽。`full_train.py` 已支持64张训练/22张验证与验证损失选模，`full_evaluate.py` 计算实例/片段检出指标；原 `train.py` 保留为四图排错入口。2026-10-26已完成首轮固定4段Bézier/16点折线各100轮对照，模型仍存在明显定位和泛化不足。

## 64/22基线复现

### F1选模与保守增强实验（2026-10-26）

该轮已完成，报告位于 `../experiments/m3a_augselect64_20261026/M3A_增强与F1选模_对照报告.md`。F1选中Bézier第100轮为6.13%、折线第95轮为5.22%；上一轮末轮分别6.01%/5.74%。本预算下没有一致收益，勿把训练/验证差距缩小或比loss选模更好直接写成增强有效。

新配置 `configs/augselect64.json` 保持网络、损失、学习率与100轮预算，增加水平翻转和轻微光度变化，并每5轮按验证实例F1@4px选模（平局依次看F1@8px、更低val loss、较早轮）。验证/测试不增强，指标和置信度沿用v1。

```powershell
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/full_train.py' --config 'PowerLine-Curve-Detection/configs/augselect64.json' --representation bezier_4 --out 'experiments/新的增强Bezier目录'
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/full_train.py' --config 'PowerLine-Curve-Detection/configs/augselect64.json' --representation polyline_16 --out 'experiments/新的增强折线目录'
```

随后使用下方相同的 `full_evaluate.py` 命令评估best/last。新配置中的best.pt指F1选模；best_loss.pt额外保留最低val loss模型，checkpoints/保留每5轮的20份推理权重，last.pt仍包含中断恢复状态。训练记录中的minimum/best_val_loss表示全程最低损失，不表示F1选中轮的损失；选中轮可从epoch_history.jsonl或best.pt的selection_val_loss读取。

增强程序 `augmentation.py` 仅变换内存训练副本，翻转只处理原图有效区域后重新补边，标签同步x→1−x，内部控制点不裁剪。光度范围为亮度/对比度±15%、饱和度/gamma±10%。无随机裁剪、模糊、噪声、擦除或遮挡。检查见 `tools/check_augmentation.py`；其预览图和验证结果位于 `../experiments/m3a_augselect64_20261026/`。汇总程序为 `tools/report_augselect64.py`。

本轮同时改变增强和选模，须同时对照上一轮末轮、本轮末轮以及本轮loss选模，不能只相对旧loss选模报告增强收益。22张验证图反复用于开发，不是独立测试结论。

### 原始无增强基线

在项目根目录PowerShell运行，使用新的输出目录：

```powershell
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/full_train.py' --representation bezier_4 --out 'experiments/新的Bézier实验目录'
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/full_train.py' --representation polyline_16 --out 'experiments/新的折线实验目录'
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/full_evaluate.py' --run 'experiments/新的Bézier实验目录'
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/full_evaluate.py' --run 'experiments/新的Bézier实验目录' --checkpoint last.pt --tag evaluation_last
```

折线目录同样运行两条评估命令。配置为 `configs/baseline64.json`：固定100轮、batch1、骨干学习率3e-5、头3e-4、5轮warmup、无增强、原分辨率，两个模型使用相同每轮训练顺序。每5轮保存最低验证总损失的 `best.pt` 与可恢复的 `last.pt`。训练中断时可在原命令追加 `--resume`，从最近保存的完整轮次恢复并裁剪该轮之后的残余日志；配置和标签哈希必须一致。

检测协议在训练前固定：置信度0.5，均距容差2/4/8px，同时要求P95与端点误差不超过2倍容差。完整实例须有相同的有效片段数且逐片段匹配。实例置信度达标但没有有效片段的query计FP，不悄悄移除。详见 `detection_metrics.py`，检查脚本为 `tools/check_detection_metrics.py`。这些是工程指标，不是AP或已验证的邻线安全容差。

结果与报告：`../experiments/m3a_baseline64_20261025/`，包括两种表示的best/last权重、全部训练日志、配置与源码快照、train/val预测、22张验证图叠加、comparison.csv与完整报告。`tools/report_baseline64.py` 从该固定目录重新生成对照报告。源码快照用于追溯；重现旧实现时应还原到本工程位置运行，快照目录本身不是独立可运行工程。

以下为先前四图排错记录和命令，仍可使用。

## 环境

直接复用 `D:\anaconda\envs\unet\python.exe`，Python 3.10.19、torch 2.9.0+cu128、torchvision 0.24.0+cu128、SciPy 1.15.3。原环境未安装、卸载或升级任何包。依赖快照在各实验的 `pip-freeze.txt`。切换机器时先建立独立环境；这里不盲目执行历史版本的安装命令。

ResNet18 ImageNet 官方权重存于 `weights/resnet18-f37072fd.pth`，来源为 torchvision 当前已安装版本的权重枚举，下载时校验 SHA-256 前缀；完整哈希在实验记录。

## 运行（在项目根目录 PowerShell）

```powershell
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/tools/check_pipeline.py'
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/train.py' --out 'experiments/自行指定新的实验目录'
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/train.py' --out 'experiments/另一个新目录' --representation polyline_16
```

输出目录必须不存在，避免覆盖已有结果。`configs/overfit4.json` 固定样本 ID、种子、容量、预算和训练前定义的排错门槛。原图不缩放，只向右下补边到 32 的倍数，归一化坐标仍以原图 W−1/H−1 定义。

RGB 单图推理（不读取标签）：

```powershell
& 'D:\anaconda\envs\unet\python.exe' 'PowerLine-Curve-Detection/infer.py' --checkpoint 'experiments/m3a_bezier4_overfit4_seed0_20261025_v2/final.pt' --image 'transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/JPEGImages/1364_20240519_173100_1_0_2_1.jpg' --out 'experiments/新的推理目录'
```

## 设计与范围

- 一个 query 对应图内物理实例，64 个 query，每实例 5 个可见片段槽；不把断段当成新导线，不跨未知间隙连接。
- 固定 4 段 Bézier 为 13 个共享端点控制点，自动满足 C0；16 点折线有 16 个节点。内部控制点无硬裁剪。
- 对片段排列进行穷举最优匹配（最多 5!=120），再做实例级 Hungarian 匹配。几何匹配考虑正反方向。
- 损失为实例存在性、片段有效性、曲线采样几何、端点、辅助控制点。空图以零实例监督，不造空曲线。
- 本次冻结预训练骨干并缓存 RGB 特征，学习投影、解码器和输出头。缓存等价性和端到端骨干反向单独检查通过。此阶段不属于全骨干微调实验。
- AMP 仅用于模型前向，匹配与损失按 FP32；初始缩放 1024，并记录跳过的梯度更新。
- 原始多边形 ignore 区域若非空会报错，尚无区域级忽略损失。容量溢出报错；不静默截断。
- `train.py` 固定轮询四图、batch=1，不使用增强、不选择最佳权重，保存第 1200 步最终权重。该入口不支持恢复训练；检查点保留优化器和 scaler 供后续扩展。
- 指标用原图像素尺度，相对人工折线计算双向采样点到线段距离。仅为匹配到且置信度≥0.5的片段统计几何，并同时报告数量、漏匹配。未计算正式实例 AP/Recall。

## 已保存的证据

- `../experiments/m3a_environment_20261025/pipeline_checks.json`：环境与数据/匹配/梯度检查。
- `../experiments/m3a_bezier4_overfit4_seed0_20261025_v2/`：Bézier 正式小样本排错结果。
- `../experiments/m3a_polyline16_overfit4_seed0_20261025/`：同样本和预算的折线排错结果。
- 首次 Bézier 尝试保留在不含 v2 的目录，首步 AMP 缩放溢出，无有效训练权重。

原人工标签、gold 和 M2 导出只读；训练前后检查 398 个受保护文件哈希。测试标签只作为不透明字节做完整性哈希，不解析几何、不训练、不选参。

## 2026-11-08 局部线迹试验

2026-12-15 全量多 Seed 对照与 `FullMask-Base-v1` 冻结：`fullmask_multiseed.py` 基于 `gold_v1_1_20261215` 与 `train_mask_manifest_v2_20261215`（1,492 全量 train）完成 `ep5` 与 `ep10` 各自 `small/full` × `seed0/1/2` 共 12 组严格确定性配对训练（模型结构不变、0 AMP 跳步）；`fullmask_multiseed_report.py` 完成 24 项独立重载复核与图表/报告生成。报告见 `../experiments/fullmask_multiseed_20261215/多seed全量规模实验与Base冻结报告.md`，正式基线定义见 `../experiments/fullmask_multiseed_20261215/baseline_definition.json`（冻结 `full_ep10` 为 `FullMask-Base-v1`，三种子短线覆盖 `80.04 ± 1.10%`、4px 精确率 `95.25 ± 0.48%`、空图假弧长 `530.0 ± 347.6px`）。训练入口拒绝覆盖已有运行目录；699 份受保护文件与 1,492 训练 RGB/选中 Mask 哈希前后一致，14 张 test 未读取。

2026-11-09 全训练池试验：`mask_pool_audit.py`审计1492 train；`fullmask_run.py`保持原结构，1490可用Mask辅助预训练＋人工64精调，与64-Mask等更新控制比较；`fullmask_report.py`输出报告与权重复核。结果`../experiments/fullmask_20261109/审计与规模实验报告.md`，仅seed0规模试验。训练入口拒绝覆盖已存在日志，不支持续训；新设置须新目录，原数据与test保留。

2026-11-09 B0正式复核：`b0_freeze.py`完成严格确定性seed0完整重复及seed0/1/2独立100+100轮；`b0_review.py`完成失败清单与权重重载复核。报告`../experiments/b0_freeze_20261109/B0基线卡与复核报告.md`。同seed完全一致，但短线跨seed69.55—76.87%，旧81.03%非稳定代表。后续对照使用该目录的三seed完整配方与权重；入口拒绝覆盖且不支持中断续训。

最新S/A/L拆分：`local_ablation.py`及`local_ablation_report.py`完成8组各100轮对照，报告`../experiments/local_ablation_20261108/实验报告.md`。本数据下增强包一致增加空图假线，困难采样有交互，附加loss普遍牺牲短线覆盖；当前检出候选为`S0A0L0/model.pt`。训练入口拒绝覆盖已有日志且不支持续训，新实验应另设目录。实际运行源码在source快照；运行后增加顶层拒绝覆盖保护，不影响已完成实验。22张val已多次开发，不能当独立测试。

同日检出专项：`local_focus.py`完成三组续训100轮的无连接对照，结果`../experiments/local_focus_20261108/实验报告.md`。`local_focus_report.py`生成图表并复核权重。原模型继续训练总体优于本次困难训练和对比度分支；局部有改善但最弱光仍全漏。正式训练入口拒绝覆盖已存在history，不支持续训；新实验需新目录和新计划。`local_focus.py`无参数为诊断入口，既有结果应只读查看，不直接重跑覆盖。

`local_data.py/local_model.py/local_graph.py/local_relation.py`实现无整线query的局部线迹与关联原型；`local_run.py`完成64图patch训练100轮及22图评价，结果在`../experiments/local_relation_20261107/实验报告.md`。选中第100轮，实例F1@4px几何32.40%、学习30.77%，学习关系未超过几何连接。旧基线预算不同，不能视为严格结构消融。

`local_verify.py`复核保存模型；`local_figures.py`生成结果图表。实际训练源码存于实验source快照。运行后入口增加拒绝覆盖保护：`local_run.py`不支持续训，不要在既有目录重跑；新实验需要先指定新目录和计划。报告包含后续人工分析，重新执行`local_report.py`会重建基础报告，须保留该分析。

四图结果仅证明数据流和少量训练样本学习正常。完整64/22数据调度、骨干微调和检出指标现已实现；下一阶段应先处理固定基线的选模指标、置信度校准、定位与空图泛化，不能从四图结果推断两种表示的泛化优劣。

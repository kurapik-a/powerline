# TTPLA 文献成绩与可比性核对

2026-12-27 · 论文讨论材料。不同协议分列，不按数值排名。未运行推理，内部测试 14 图未访问。

## 本地三种子复算

采用[混合域评测程序](../../experiments/mixed_domains_v2_20261226/eval_mix_v2.py)第 231–240、273 行的导线像素交并统计。D4b 的[评测程序](../../experiments/mixed_domains_v3_20261227/eval_mix_v3.py)调用同一实现。每个种子分别汇总全部图像的交集 I、并集 U，计算 IoU = I/U、像素 F1 = 2I/(I+U)。按种子取均值及样本标准差。热度阈值 0.5，排除无效像素，864×486。输入为两个实验目录内各个 seed 的 tt_val.csv 与 tt_test.csv。[D1 目录](../../experiments/mixed_domains_v2_20261226/D1_long_anchor/) · [D4b 目录](../../experiments/mixed_domains_v3_20261227/D4b_tt_empty_ohem001/)

|权重|划分|像素 F1 (%)|像素 IoU (%)|
|---|---|---:|---:|
|D1|val109|71.21 ± 0.66|55.30 ± 0.79|
|D1|test220|70.45 ± 0.40|54.38 ± 0.48|
|D4b|val109|72.12 ± 0.70|56.40 ± 0.86|
|D4b|test220|71.11 ± 0.46|55.17 ± 0.56|

[完整 D1 的关联结果](../../experiments/pre_unseal_benchmarks_20261227/d1_vs_d4b_ttpla_assoc_summary.csv)另报骨架 F1@4 为 85.13%、导线掩膜 AP 5.82、水平框 AP 26.79。这三项分别评价容差下的中心线定位、实例掩膜与实例框。语义像素成绩来自前端热度图，不能归给关联器。

## 文献对照

|来源|作者实验|可比性|
|---|---|---|
|[PL-UNeXt 表 1、2](https://arxiv.org/pdf/2303.04413#page=4)|TTPLA 512×512，F1 70.60%、IoU 54.60%。VITL 平均 mIoU 68.41%|作者沿用 PLGAN 设置，未在文中给出与本地逐图一致的清单。指标最接近，分辨率、聚合及数据预算未对齐|
|[DUFormer 第 4.1 节、表 1](https://arxiv.org/pdf/2304.05821#page=8)|TTPLA 1124 训、107 验，1920×1080，F2 85.96%、IoU 74.44%。同表 SegFormer-B2 的 F2 82.51%、IoU 71.59%|F2 偏重召回，不能与 F1@4 比。B2 不等于 B0|
|[LineGeoDet 第 2.1 节、表 5](../../doc/A_输电线直接相关/A05_Liu2026_LineGeoDet_RemoteSensing18-4208.pdf)|TTPLA 982 训、252 验，视频隔离，4K 局部有向走廊框 AP50 69.64、AP50:95 27.71；另测 PLD-UAV|匹配单元是局部有向段，不能和整根轴对齐框 AP 排名|
|[LUM-Net 表 2、3](../../doc/A_输电线直接相关/A19_LUM-Net_CrispPowerLineDetection_Electronics2025.pdf)|公开 PLDU 和 PLDM 的 ODS 分别为 0.969 和 0.943，边缘 AP 分别为 0.965 和 0.925|未报告 TTPLA，边缘 AP 与 COCO 实例 AP 不同|
|[SegFormer-B0](https://github.com/NVlabs/SegFormer) 与 [Mask R-CNN](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md)|两者均有公开实现，原始论文的通用场景成绩不用于 TTPLA 排名|前者可作语义对照，后者可作实例对照|

另见 [TTPLA 作者仓库](https://github.com/R3ab/ttpla_dataset) 中 YOLACT 配置与权重。可考虑在相同 220 张上选 cable 单类别重新计分，先核实其训练数据版本及与测试集的重叠情况。

## 划分审计

[训练清单](../../experiments/p0_transfer_20261226/train.txt)与[测试清单](../../experiments/p0_transfer_20261226/test.txt)没有同名文件。按 LineGeoDet 使用的首个下划线前整数分组，测试集 80 个前缀中有 65 个也出现在训练集，涉及 205/220 张测试图。这是前缀重叠统计，不代表重复图像或已确认的拍摄元数据。正文宜写“TTPLA 作者划分”，不据此主张跨视频独立泛化。若另做视频隔离实验，须重新划分并训练，不能直接拿现有模型评价重分后的留出集。


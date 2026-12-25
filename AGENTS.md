# 项目接续说明

项目根目录：`D:\实验室\paper\paper_work`（已于 2026-12-15 从旧机 `D:\DeepLearning\paper_work` 迁移适配）。
Python 环境：`D:\ProgramData\anaconda3\envs\unet\python.exe`（Python 3.10.19、torch 2.9.0+cu128、RTX 5080）。

## 每次开始前

1. 阅读 `输电线自适应BezierTransformer_研究实施方案.md`。
2. 阅读 `研究进度与交接.md`，再核对当前磁盘状态；记录中的计数只是快照。
3. 用户本轮的新指示优先于历史方案。按阶段推进，完成工作后更新交接记录。

## 已确定的研究主线

- 固定摄像头输电线图像，逐根可辨识子导线的多实例中心线/分段三次 Bézier 检测。
- 先验收人工标签并做 M2 表示比较，再固定表示 Transformer 基线，然后自适应段数，最后有可靠真值的遮挡与时序实验。
- 暂不做舞动等级判断，不重新制作整套像素分割标签。
- 单图 instance_id、同束 group_id、跨帧 track_id 分开；同一根线的可见断段可共用 instance_id。
- 强光或遮挡的不可见区间不能把猜测线条当作精确真值。可控合成遮挡保留遮挡前真值。

## 现有资源与保护规则

- 主数据目录：`transmission_line_dataset_v1_20261024/`，共 2,132 张去重图像。
- 100 张复核主标签：`review100/annotations/`；用户已经投入大量人工修订。
- 不运行初始生成脚本覆盖人工标签。所有批量标签修改前备份，并区分 human_verified、auto_suggested 与 pseudo_label。
- 原始数据来源位于方案中记录的另一个 D 盘路径，保持原件。
- `training_ready=true` 不等于已经通过独立科研质量验收。
- 保持 train/val/test 归属与版本可追溯，不能把测试真值用于训练后仍宣称独立测试。

## 研究判断

BeMapNet 已研究分段 Bézier 与段数预测，不能把简单增加段数头直接宣称为全新创新。基线、消融、数据质量和场景问题的改进必须有实际证据。

不要虚构训练完成、模型效果、遮挡真值、摄像头元数据或实验结果。旧版复核界面仍可继续使用，先查看 `打开标签复核.bat` 和 `review100/server_url.txt`。

from pathlib import Path
import json,collections,datetime,importlib.util,sys,re

ROOT=Path(r'D:\DeepLearning\paper_work');DATA=ROOT/'transmission_line_dataset_v1_20261024';REV=DATA/'review100';selection=json.loads((REV/'selection.json').read_text(encoding='utf-8'));documents=[];pending=[]
for s in selection:
    d=json.loads((REV/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));documents.append((s,d))
    if d.get('review_status')!='reviewed':pending.append({'index':s['index'],'id':s['id'],'saved':bool(d.get('last_saved_at')),'curves':len(d['curves']),'missing_ids':sum(c.get('physical_instance_id') in [None,''] for c in d['curves']),'needs_review_curves':sum(c['status']=='needs_review' for c in d['curves'])})
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
snapshot={'captured_at':stamp,'root':str(ROOT),'data_root':str(DATA),'source_images':2279,'deduplicated_images':len(list((DATA/'VOCdevkit/VOC2007/JPEGImages').glob('*.jpg'))),'split_counts':{sp:len((DATA/'VOCdevkit/VOC2007/ImageSets/Segmentation'/(sp+'.txt')).read_text().split()) for sp in ['train','val','test']},'review_images':len(documents),'saved_images':sum(bool(d.get('last_saved_at')) for _,d in documents),'reviewed_images':sum(d.get('review_status')=='reviewed' for _,d in documents),'training_ready_images':sum(bool(d.get('training_ready')) for _,d in documents),'reviewed_by_split':dict(collections.Counter(d['split'] for _,d in documents if d.get('review_status')=='reviewed')),'pending':pending,'python_checked':sys.executable,'python_version':sys.version.split()[0],'packages_found':{m:importlib.util.find_spec(m) is not None for m in ['torch','torchvision','numpy','scipy','skimage','cv2','sklearn']},'workspace_mp4_count':len(list(ROOT.rglob('*.mp4'))),'gpu_observed':'NVIDIA GeForce RTX 5060 Ti','gpu_memory_MiB_observed':16311,'driver_version_observed':'591.86','snapshot_limit':'Counts describe saved disk files only; browser drafts and other Python environments were not inspected.'}
snapshot_path=DATA/'audit/research_snapshot_20261024.json';snapshot_path.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
pending_rows='\n'.join(f"| {p['index']} | {'已保存，未确认' if p['saved'] else '尚无保存记录'} | {p['curves']} | {p['missing_ids']} | {p['needs_review_curves']} |" for p in pending)
text=f'''# 研究进度与交接

最后核对：{stamp}（北京时间）。这是磁盘快照，用户在页面上的未保存修改不包含在内。

## 下一位接续者先看这里

主方案为 [输电线自适应BezierTransformer_研究实施方案.md](输电线自适应BezierTransformer_研究实施方案.md)。当前位于 **S0 标签验收 → M2 表示比较** 的衔接阶段；尚未启动模型训练，不要直接跳到自适应 Transformer 或时序模块。

用户要求保留本方案，以便后续会话接续。先读方案和本记录，再按实际文件核对。不要重新要求用户提供最初的 10—20 张数据，也不要覆盖已经投入大量人工的标签。

## 已确定的方向

固定摄像头 RGB 图像 → 逐根子导线的多实例有序中心线/分段三次 Bézier → 自适应曲线段数 → 可见性与遮挡处理 → 有视频和可靠标注后开展时序补全。

暂不做舞动等级分类，不重做全套像素级语义分割数据。保留现有 Mask 与分割方法作为标签辅助和基线。

## 已完成的工作

- 实际读取并检查原始 2,279 对 RGB/Mask，完成配对、分辨率、像素类别、连通域、骨架和样例分析。
- 保留原件，建立独立数据副本：`{DATA}`。
- 去掉 147 个完全重复图副本，保留 2,132 张图；147 组同图异标的另一份 Mask 单独保存，冲突没有被宣称全部解决。
- 完成当前 train/val/test = 1,492/320/320 划分，同规则识别的近重复组不跨集合；尚非元数据验证的机位/序列独立划分。
- 选出 100 张代表图；建立可编辑中心线、Bézier、骨架与叠加图。
- 复核工具支持拖点、补线、增删点/线、Delete/Backspace 删节点、撤销/重做、保存备份。
- 第 74—100 张曾预填编号，加入按实例着色、建议短枝清理、人工检查后一键通过；预填不等于人工真值。
- 完成主方案、项目接续说明和本进度记录。

## 当前文件状态

| 项目 | 当前快照 |
|---|---:|
| 代表图 | {len(documents)} |
| 有保存记录 | {snapshot['saved_images']} |
| 已确认 reviewed | {snapshot['reviewed_images']} |
| 工具判定 training_ready | {snapshot['training_ready_images']} |
| 已确认训练/验证/测试图 | {snapshot['reviewed_by_split'].get('train',0)} / {snapshot['reviewed_by_split'].get('val',0)} / {snapshot['reviewed_by_split'].get('test',0)} |

用户表示已标完，但读取文件时尚有以下未确认项目。可能尚未保存或没有最后点击通过，应先重新读取状态，不推断用户未做工作。

| 样本编号 | 文件状态 | 候选曲线数 | 空白实例 ID 数 | 待核验曲线数 |
|---|---|---:|---:|---:|
{pending_rows}

`training_ready` 是工具逻辑状态，不等于独立质量验收通过。之前人工视觉抽查为 18 张；发现第 67 张 `c002`（实例 ID 2）末端回折。下一步检查它是否已经修正，不自动覆盖人工坐标。

完整快照在 `transmission_line_dataset_v1_20261024/audit/research_snapshot_20261024.json`。

## 数据和工具的准确位置

- 整理后图像：`transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/JPEGImages/`
- 语义 Mask：`transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/SegmentationClass/`
- 划分：`transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/ImageSets/Segmentation/`
- 100 张主标签：`transmission_line_dataset_v1_20261024/review100/annotations/`
- 初始自动标签：`transmission_line_dataset_v1_20261024/review100/initial_annotations/`
- 编辑历史备份：`transmission_line_dataset_v1_20261024/review100/backups/`
- 同图异标备选：`transmission_line_dataset_v1_20261024/annotation_conflicts/`
- 上一轮复核报告：`transmission_line_dataset_v1_20261024/audit/user_review_20261024/复核质量检查与预填说明.md`
- 启动复核：双击 `transmission_line_dataset_v1_20261024/打开标签复核.bat`
- 当前/最近服务地址：读取 `review100/server_url.txt`；不能假定历史端口一直有效。服务不在线时用启动器唤醒。

## 已明确的标注约定

1. 每根可辨识子导线独立实例 ID，ID 仅在单张图内有效。
2. 强光/遮挡两侧能确认是同一根线时，两个可见片段共用 ID，中间未知部分留空。
3. 物理实例、可见片段、Bézier 分段、导线束与跨帧轨迹是不同概念。
4. `group_id` 和 `track_id` 尚未形成完整标注，不能从现有默认字段臆造。
5. 当前 `visible_candidate` 不是经过人工标注的真实遮挡状态。

## 接下来按此顺序做

1. **S0 验收**：读取最新保存状态，处理未确认项与已知几何问题，确定目标范围和 Mask 来源。
2. **统一导出**：按同图 `physical_instance_id` 聚合多个可见片段，生成可追溯的 gold v1 和审核清单。
3. **M2**：用相同人工中心线比较固定关键点、固定段数和自适应分段表示，确定容差、K 定义和容量。
4. **环境**：建立独立训练环境，验证 GPU 实际前向/反向与算子兼容性。
5. **M3A**：固定表示基线，从单图叠加、少量训练图过拟合检查开始，再独立验证。
6. **M3B**：加入自适应段数，与固定段数做相同条件下的实验。
7. **M4**：先做有已知曲线真值的合成遮挡，再在连续视频和 track_id 准备后开展时序补全。

不立即要求把剩余 2,032 张全部重画。根据转换错误、基线表现和学习曲线分批扩充，区分人工真值与伪标签。测试数据不进入训练。

## 环境快照和未完成事项

本轮检查 `D:\\anaconda\\python.exe`：Python {snapshot['python_version']}；NumPy/SciPy/scikit-image/Pillow 等图像处理库可用，torch/torchvision/cv2 在该解释器下未检出，其他环境未全面检查。

驱动报告 RTX 5060 Ti，约 16 GB 显存，驱动 591.86。尚未为该 GPU 安装并验证本项目训练环境。当前目录未发现 MP4 视频，不代表其他磁盘不存在视频。

尚未实现完整训练数据适配器、固定表示检测模型、自适应头、训练/评估程序、视频标注和时序模型。方案列出的目标目录/脚本均属于拟建内容，不得说成已经完成。

## 重要研究边界

BeMapNet 已存在分段 Bézier 与段数预测，BézierFormer 已存在曲线 query/注意力设计。最终贡献需要通过输电线密集实例、可见性、复杂度控制及可靠实验论证，不能把借鉴模块直接宣称原创。

真实不可见区域没有可靠真值时，不能拿猜测轨迹计算“补全精度”；模拟遮挡则保留退化前真值。单帧图内 ID 也不能当作稳定视频 track_id。

## 更新规则

每完成一个有实际产出的阶段，更新本文件：日期、完成内容、准确路径、版本、检查结果、下一步和仍有疑问的事项。不要把拟定阈值写成实验结论，不虚构指标、图表或 GPU 训练结果。
'''
(ROOT/'研究进度与交接.md').write_text(text,encoding='utf-8')
print(json.dumps({'captured_at':stamp,'reviewed_images':snapshot['reviewed_images'],'pending_indices':[p['index'] for p in pending],'saved_files':['输电线自适应BezierTransformer_研究实施方案.md','研究进度与交接.md','AGENTS.md']},ensure_ascii=True,indent=2))

from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,datetime
ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100';OUT=ROOT/'audit/user_review_20261024';ss=json.loads((REV/'selection.json').read_text(encoding='utf-8'));s=ss[66];d=json.loads((REV/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));c=next(c for c in d['curves'] if c['candidate_id']=='c002');im=Image.open(ROOT/'VOCdevkit/VOC2007/JPEGImages'/(s['id']+'.jpg')).convert('RGB');box=(140,445,215,512);zoom=4
canvas=Image.new('RGB',(690,330),'white');draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18);draw.text((5,3),'#67 c002 / ID 2: last point doubles back',font=font,fill='black');original=im.crop(box).resize((300,268),Image.Resampling.NEAREST);canvas.paste(original,(0,45));canvas.paste(original,(350,45))
def q(p):return (350+(p[0]-box[0])*zoom,45+(p[1]-box[1])*zoom)
draw.line([q(p) for p in c['centerline'] if p[1]>=445],fill=(0,240,240),width=3)
for k,p in enumerate(c['centerline'][-3:],len(c['centerline'])-2):
    x,y=q(p);draw.ellipse((x-5,y-5,x+5,y+5),fill='red');draw.text((x+8,y-8),str(k),font=font,fill='red',stroke_width=1,stroke_fill='white')
draw.text((5,24),'Original (left) / saved centerline and last 3 vertices (right)',font=font,fill='black');canvas.save(OUT/'sample_067_endpoint_issue.png')
report='''# 已标样本质量检查与剩余样本预填

检查日期：2026-10-24。

## 当前结论

你的标注已明显清理了初始候选中的分叉碎片、串线和漏线，整体方向正确，可以继续作为初步训练标签的人工整理基础。但本次只对 18 张代表图做了视觉抽查，不能判定整批标注全部合格，也没有估计标注准确率。

全量读取 100 个主标签：71 张有保存记录，68 张已确认完成。20 张存在中心线修改、删线或手工补线。对已确认图的格式检查未发现越界、非有限坐标、缺失实例 ID。中心线到原语义 Mask 的最大外部距离约 3 像素；由于原 Mask 自身较粗且可能粘连，这项检查仅说明总体没有明显偏离原标注，不能证明每根导线归属与完整性正确。

视觉抽查样本为第 1、3、14、18、22、34、42、49、50、61、66、67、68、69、70、71、72、73 张。相应原图/保存中心线/Mask 三联图保存在本目录。

## 需要回看的位置

- **第 67 张，c002，实例 ID 2**：最后三个节点约为 `(173.67,478.80) → (176.63,510.28) → (173.67,488.80)`，最后一步向上折回约 21 像素。建议核对原图后删除最后一个回折节点，或将它修正到正确的下端点。没有改动你已保存的坐标。
- 第 41 张：还有 1 条候选处于待核验，尚未确认整图。
- 第 62 张：编号和单条状态已齐，但整图尚未确认；检查完可用新的一键通过按钮。
- 第 73 张：当前已保存文件仍是未填写实例 ID 的候选，可能你正在页面里继续操作。保留现状，避免覆盖未保存的工作。
- 第 17、35 张：空 Mask，尚未人工确认是否为正确负样本。

多片段共享一个实例 ID 本身是合法的；同一根线的断段可以共号。ID 数字在不同图片间无需对应。关键仍是避免把相邻导线合成同一个实例，并确认目标范围内没有漏线。

![第67张末端回折](sample_067_endpoint_issue.png)

## 已为第 74—100 张完成的预填

27 张、共 520 条候选曲线的数字实例编号已经预填，并同步到 `annotations/`、`centerlines/`、`bezier/`、`labelme/`。当前全部保持未复核状态。

参考你已确认样本中的数字编号与同线片段归属，在图像结构和路径位置相似时使用邻近已标样本辅助匹配；相似性不足时使用图内排序编号，并只尝试连接很近且切向相容的断段。预填没有修改中心线坐标，也没有自动删除任何候选。这次是几何匹配和填写辅助，没有训练一个新模型。

匹配规则给出的高/中/低置信度候选分别为 25/35/460 条。低置信度通常意味着只完成编号填写，物理归属仍需检查；它不表示这些曲线一定错误，也不是经过人工验证的概率。对差异较大的视角，不能直接照搬别的图的物理编号。

另标出了 19 条“短且横向靠近长路径”的疑似短枝，仅作为清理建议。这些也可能是真实短线段，需对照原图后再操作。

## 更省操作的新界面

- **预填空白编号**：只补当前图空白 ID，已有编号保留。
- **按实例着色**：同编号的可见片段同色，方便看出是否错误归并。
- **清理建议短枝**：在你确认后批量去掉提示的短枝，支持 Ctrl+Z 撤销；保存前不会写入标签文件。
- **检查无误，一键通过本图**：你完成整图检查并确认后，将剩余候选批量设为已核验，确认完整性并保存，省去逐条改状态。

建议：保存当前页面的工作后，打开 `http://127.0.0.1:3078/?sample=74` 或刷新页面。第 74 张属于比较复杂的过曝/断段样本，编号预填不等于归属已正确；第 80、81、86、94 张与之前样本的匹配更强，可优先体验批量确认流程。

为保护进度，已备份全部现有标签；提交前逐文件检查是否有人新保存，避免覆盖并发修改。第 1—73 张主标签在本次预填前后保持字节一致。预填备份路径和逐图摘要分别见 `prefill_applied.json`、`prefill_proposal_summary.json`。

新界面逻辑已检查：预填不会自动标为通过；取消确认不会改变复核状态；显式确认才批量通过；建议短枝清理可撤销。没有用界面把你的任何一张图假标为完成。
'''
(OUT/'复核质量检查与预填说明.md').write_text(report,encoding='utf-8')
readme=ROOT/'README_先读我.md';text=readme.read_text(encoding='utf-8-sig');text+='\n\n## 2026-10-24 复核辅助更新\n\n第 74—100 张已预填数字实例编号，均仍待人工确认。可使用“按实例着色”“预填空白编号”“清理建议短枝”和“检查无误，一键通过本图”减少重复填写。详见 `audit/user_review_20261024/复核质量检查与预填说明.md`。\n';readme.write_text(text,encoding='utf-8');print('Review findings saved.')

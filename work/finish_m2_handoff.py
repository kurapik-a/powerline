from pathlib import Path
import json,hashlib,sys,shutil
import numpy as np
root=Path(r'D:\DeepLearning\paper_work');sys.path.insert(0,str(root/'tools'))
from m2_representation_study import tessellate
out=root/'experiments/m2_goldv1_20261025_v3'
gold=root/'transmission_line_dataset_v1_20261024/exports/reviewed_curves_gold_v1_20261025'
manifest=json.loads((gold/'manifest.json').read_text());meta={x['image_id']:x for x in manifest}
count=0;outside=[]
for path in (out/'labels_train_val').glob('*.json'):
    d=json.loads(path.read_text());assert d['split'] in ['train','val'] and d['split']==meta[d['image_id']]['split']
    assert len(d['instances'])==meta[d['image_id']]['instances']
    count+=1
    for i in d['instances']:
        for f in i['fragments']:
            p=np.asarray(f['polyline_xy'])
            for name,r in f['representations'].items():
                if 'K'in r:
                    cps=np.asarray(r['control_points_xy']);shared=np.asarray(r['shared_points_xy']);norm=np.asarray(r['shared_points_normalized'])
                    assert shared.shape==(3*r['K']+1,2) and cps.shape==(r['K'],4,2)
                    assert np.allclose(shared,norm*[d['width']-1,d['height']-1])
                    assert np.allclose(cps[0,0],p[0]) and np.allclose(cps[-1,-1],p[-1])
                    q=tessellate(cps)
                    extra=max(0.,float(-q[:,0].min()),float(-q[:,1].min()),float(q[:,0].max()-(d['width']-1)),float(q[:,1].max()-(d['height']-1)))
                    if extra>.5:outside.append({'image_id':d['image_id'],'fragment_id':f['fragment_id'],'method':name,'max_sampled_outside_px':extra})
                else:
                    assert np.asarray(r['points_xy']).shape==(16,2)
                    assert np.allclose(np.asarray(r['points_normalized'])*[d['width']-1,d['height']-1],r['points_xy'])
assert count==86
(out/'export_validation.json').write_text(json.dumps({'images':count,'schema_and_roundtrip':'passed','endpoints':'passed','split_membership':'passed','sampled_out_of_bounds_over_0_5px':outside},indent=2))
# Refresh only the changed figure block, without rerunning the numerical experiments.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
v=json.loads((out/'summary.json').read_text())
source=(root/'tools/m2_finalize.py').read_text(encoding='utf-8')
block=source[source.index('plt.rcParams.update'):source.index('fig,axs=plt.subplots(1,2,figsize=(11,4)')]
exec(block,{'plt':plt,'summaries':v,'OUT':out,'selected':'adaptive_floor1'})
shutil.copy2(root/'tools/m2_finalize.py',out/'finalize_snapshot.py')
for name in ['m2_goldv1_20261025','m2_goldv1_20261025_v2']:
    (root/'experiments'/name/'已被v3取代.md').write_text('本目录保留探索记录。正式 M2 结果请阅读 ../m2_goldv1_20261025_v3/M2_实验报告.md。\n',encoding='utf-8')
report=out/'M2_实验报告.md'
text=report.read_text(encoding='utf-8')
text+=f'\n## 导出验收补充\n\n86 张训练/验证标签的实例数、划分、共享控制点形状、归一化往返、端点一致性检查通过。新 Bézier 曲线采样越过图像边界超过 0.5px 的条目数：{len(outside)}，明细见 export_validation.json。内部控制点允许越界，不对控制点机械裁剪。\n'
report.write_text(text,encoding='utf-8')
handoff=root/'研究进度与交接.md'
old=handoff.read_text(encoding='utf-8')
latest='''# 研究进度与交接

最后更新：2026-10-25（北京时间）。本段覆盖下方所有历史快照。

## 最新进展：M2 已完成，下一步 M3A 固定表示试训

- 100/100 已人工确认并通过自动格式/几何检查，第 67、76 张回折已修正，无结构警告。人工原件未改写。
- 冻结标签：`transmission_line_dataset_v1_20261024/exports/reviewed_curves_gold_v1_20261025/`。942 个图内实例、1018 个可见片段；64/22/14 划分保持。gold 是人工参考版，不是独立全量语义复核认证。
- 正式 M2 报告：`experiments/m2_goldv1_20261025_v3/M2_实验报告.md`。v1/v2 为被取代的探索结果。
- 86 张 train/val、897 个片段，15 种表示。14 张测试图未读入 M2 几何实验或选参。3 张空图保留。
- 初步自适应：容差 `max(1px,0.002×对角线)`；验证集平均 K=1.820、几何坐标标量 12.921、平均重建误差 0.315px、最坏最大偏差 2.151px。这不是检测精度。
- M3A 起步：固定 4 段 Bézier + 16 点折线对照，保留固定 8 段补充；不跳过固定表示基线直接做完整自适应模型。
- train/val 最大 K=21，暂设 K容量24；最大同实例片段数5，F容量5；单图最多33实例，暂设64实例query。配置在 `M3_起步配置.json`，超容量报错/记录，不截断。
- `labels_train_val/` 已导出86图实例→可见片段，含16点、固定4段和自适应控制点及归一化坐标，不包含测试。内部 Bézier 控制点可以越界，不硬裁剪。
- 完成数值自检、采样密度收敛、扰动稳定性、4组困难可视化和哈希验收。0.5px节点法向扰动下验证K不变71.9%，并非十分稳定；仍需后续软监督/标签规则研究。
- 密集邻线提示：23.3%验证片段的最大拟合偏差超过估计邻线间距的1/4。该比例不是串线率；临时容差不等于科研最优。
- 尚未安装训练依赖、配置新训练环境或训练模型。未运行 M1 完整转换算法评测，不能把 M2 当作转换算法已全面合格。

**立即下一步：** 建立隔离训练环境 → 验证 RTX 5060 Ti 前向/反向 → 实现标签适配与叠加 → 固定表示在2—4张训练图过拟合检查 → 首批64图训练/22图验证。若先做片段检测，必须明确它不同于物理实例检测；完整实例需处理F槽。

可复现程序：`tools/m2_representation_study.py`；补充报告程序：`tools/m2_finalize.py`（目前绑定v3路径）。详细协议和证据以报告为准。

不要让用户重标2032张，不覆盖人工标签/冻结版，不把离线重建优势当作Transformer实测优势。继续保留原划分，正式论文仍需元数据分组和更独立测试。

---

## 2026-10-24 历史记录（以下已由上方新状态取代）

'''
handoff.write_text(latest+old.split('\n',1)[1],encoding='utf-8')
plan=root/'输电线自适应BezierTransformer_研究实施方案.md'
p=plan.read_text(encoding='utf-8')
note='''
> 2026-10-25 执行更新：100张人工确认并已冻结 gold v1，原67/76两处回折修正，M2离线比较完成。正式报告见 `experiments/m2_goldv1_20261025_v3/M2_实验报告.md`，下一步为M3A固定表示试训。下文2026-10-24计数和待办为制定时快照，最新状态以《研究进度与交接.md》为准。尚未进行模型训练。
'''
plan.write_text(p.replace('\n\n版本：','\n'+note+'\n版本：',1),encoding='utf-8')
(root/'work/latest_m2_path.txt').write_text(str(out),encoding='utf-8')
(out/'artifact_sha256.json').write_text(json.dumps({str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='artifact_sha256.json'},indent=2),encoding='utf-8')
print(json.dumps({'export_images':count,'out_of_bounds':outside,'handoff_updated':True},ensure_ascii=True))

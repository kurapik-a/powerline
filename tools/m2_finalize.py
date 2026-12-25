"""Stability experiments, versioned train/val labels, figures, and report for M2."""
from pathlib import Path
import json,csv,hashlib,collections,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from m2_representation_study import adaptive_bezier,clean,tessellate,dump,write_csv

ROOT=Path(r'D:\DeepLearning\paper_work')
OUT=ROOT/'experiments/m2_goldv1_20261025_v3'
GOLD=ROOT/'transmission_line_dataset_v1_20261024/exports/reviewed_curves_gold_v1_20261025'
assert json.loads((OUT/'run_status.json').read_text())['complete']
rows=list(csv.DictReader((OUT/'per_fragment_metrics.csv').open(encoding='utf-8-sig')))
summaries=json.loads((OUT/'summary.json').read_text())
geoms=json.loads((OUT/'representations_train_val.json').read_text())
manifest=json.loads((GOLD/'manifest.json').read_text())
docs={m['image_id']:json.loads((GOLD/m['label_file']).read_text(encoding='utf-8')) for m in manifest if m['split'] in ['train','val']}
meta={m['image_id']:m for m in manifest}
lookup={(r['image_id'],r['fragment_id'],r['method']):r for r in rows}
stability=[]
methods=['adaptive_0.001','adaptive_0.002','adaptive_floor1','adaptive_2px']
for di,(image_id,d) in enumerate(docs.items()):
    diag=float(np.hypot(d['width'],d['height']))
    for inst in d['instances']:
        for f in inst['fragments']:
            p=clean(f['polyline_xy'])
            if tuple(p[-1][::-1])<tuple(p[0][::-1]):p=p[::-1].copy()
            tangent=np.gradient(p,axis=0);tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
            normal=np.column_stack((-tangent[:,1],tangent[:,0]))
            seed=int.from_bytes(hashlib.sha256((image_id+'/'+f['fragment_id']).encode()).digest()[:4],'little')
            rng=np.random.default_rng(seed)
            for sigma in [.25,.5]:
                for repeat in range(3):
                    jitter=rng.normal(0,sigma,len(p));jitter[[0,-1]]=0
                    perturbed=clean(p+normal*jitter[:,None])
                    for method in methods:
                        tol={'adaptive_0.001':.001*diag,'adaptive_0.002':.002*diag,'adaptive_floor1':max(1.,.002*diag),'adaptive_2px':2.}[method]
                        k=len(adaptive_bezier(perturbed,tol));base=int(lookup[(image_id,f['fragment_id'],method)]['K'])
                        stability.append({'image_id':image_id,'fragment_id':f['fragment_id'],'split':d['split'],'method':method,
                                          'normal_jitter_std_px':sigma,'repeat':repeat,'base_K':base,'perturbed_K':k,'delta_K':k-base})
    if (di+1)%20==0:print(f'Stability {di+1}/{len(docs)}',flush=True)
write_csv(OUT/'k_stability_trials.csv',stability)
st=[]
for split in ['train','val']:
    for method in methods:
        for sigma in [.25,.5]:
            rr=[r for r in stability if r['split']==split and r['method']==method and r['normal_jitter_std_px']==sigma]
            st.append({'split':split,'method':method,'sigma_px':sigma,'trials':len(rr),
                       'same_K_fraction':float(np.mean([r['delta_K']==0 for r in rr])),
                       'mean_abs_delta_K':float(np.mean([abs(r['delta_K']) for r in rr])),
                       'p95_abs_delta_K':float(np.percentile([abs(r['delta_K']) for r in rr],95)),
                       'max_perturbed_K':max(r['perturbed_K'] for r in rr)})
write_csv(OUT/'k_stability_summary.csv',st);dump(OUT/'k_stability_summary.json',st)

selected='adaptive_floor1'
chosen=[r for r in rows if r['method']==selected]
kmax=max(int(r['K']) for r in chosen)
fmax=max(len(i['fragments']) for d in docs.values() for i in d['instances'])
qmax=max(len(d['instances']) for d in docs.values())
# Padding capacities are engineering choices, never used to truncate actual labels.
K_CAP=int(np.ceil(kmax/4)*4);F_CAP=fmax;Q_CAP=max(64,int(np.ceil(qmax/16)*16))
decision={'stage':'M2 offline representation study complete; M3 training not started',
          'selected_for_initial_adaptive_experiments':selected,'tolerance_px':'max(1.0, 0.002 * hypot(width,height))',
          'reason':'pixel floor avoids excessive fitting of subpixel polyline detail in low-resolution images; maximum-error tradeoff retained',
          'fixed_baseline':'bezier_4','keypoint_baseline':'polyline_16','additional_fixed_comparison':'bezier_8',
          'observed_train_val_max_K':kmax,'initial_K_capacity':K_CAP,'observed_max_fragments_per_instance':fmax,
          'initial_F_capacity':F_CAP,'observed_max_instances_per_image':qmax,'initial_instance_queries':Q_CAP,
          'capacity_overflow_policy':'raise/report; never silently truncate; newly added data requires new capacity audit',
          'smoothing':'none','orientation':'endpoint ascending (y,x)','coordinates':'pixel xy; normalized by width-1 and height-1',
          'K_label_definition':'greedy maximum parameterized residual split on original-vertex-inclusive 0.75px resampling; not globally minimum',
          'formal_status':'provisional engineering configuration, not proof of best research setting',
          'split_policy':'train/val only; test excluded from fitting exports and parameter selection',
          'counts':{s:sum(d['split']==s for d in docs.values()) for s in ['train','val']}}
dump(OUT/'M3_起步配置.json',decision)
export=OUT/'labels_train_val';export.mkdir(exist_ok=True)
for image_id,d in docs.items():
    dest={k:v for k,v in d.items() if k not in ['instances','source_annotation_path']}
    dest.update(schema_version='powerline_m2_1.0',source_gold_label=str(GOLD/'labels'/(image_id+'.json')),instances=[])
    for inst in d['instances']:
        ii={k:v for k,v in inst.items() if k!='fragments'};ii['fragments']=[]
        for f in inst['fragments']:
            key=image_id+'/'+f['fragment_id'];g=geoms[key]
            p=clean(f['polyline_xy']);reverse=tuple(p[-1][::-1])<tuple(p[0][::-1])
            if reverse:p=p[::-1]
            ff={k:v for k,v in f.items() if k not in ['bezier_segments','polyline_xy']}
            ff.update(polyline_xy=p.tolist(),source_direction_reversed=bool(reverse),representations={})
            for name in ['polyline_16','bezier_4',selected]:
                geo=g[name]
                if geo['control_points_xy'] is None:
                    ff['representations'][name]={'points_xy':geo['polyline_xy'],'points_normalized':(np.asarray(geo['polyline_xy'])/[d['width']-1,d['height']-1]).tolist()}
                else:
                    cps=np.asarray(geo['control_points_xy']);shared=np.vstack([cps[0,0:1]]+[cp[1:] for cp in cps])
                    assert all(np.allclose(a[-1],b[0]) for a,b in zip(cps[:-1],cps[1:]))
                    ff['representations'][name]={'K':len(cps),'control_points_xy':cps.tolist(),'shared_points_xy':shared.tolist(),
                          'shared_points_normalized':(shared/[d['width']-1,d['height']-1]).tolist(),
                          'max_reconstruction_error_px':float(lookup[(image_id,f['fragment_id'],name)]['max_px'])}
            ii['fragments'].append(ff)
        dest['instances'].append(ii)
    dump(export/(image_id+'.json'),dest)
for split in ['train','val']:
    (OUT/f'{split}.txt').write_text('\n'.join(k for k,d in docs.items() if d['split']==split)+'\n',encoding='utf-8')

# Per-resolution breakdown and tail diagnostics.
res=[]
for wh in sorted({(d['width'],d['height']) for d in docs.values()}):
    for method in ['bezier_4','adaptive_0.002',selected]:
        rr=[r for r in rows if r['method']==method and (docs[r['image_id']]['width'],docs[r['image_id']]['height'])==wh]
        if rr:res.append({'resolution':f'{wh[0]}x{wh[1]}','method':method,'fragments':len(rr),'mean_K':float(np.mean([int(r['K']) for r in rr])),
                          'max_K':max(int(r['K']) for r in rr),'mean_error_px':float(np.mean([float(r['mean_px']) for r in rr]))})
write_csv(OUT/'resolution_breakdown.csv',res)
hard=sorted([r for r in rows if r['method']=='bezier_4'],key=lambda r:float(r['max_px']),reverse=True)[:20]
write_csv(OUT/'difficult_fragments_top20.csv',hard)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
v=[r for r in summaries if r['split']=='val']
for names,label,color in [(['polyline_'+str(n) for n in [8,16,32,64]],'Uniform polyline','#3677ac'),
                         (['bezier_'+str(k) for k in [1,2,4,8]],'Fixed cubic pieces','#d88924'),
                         (['adaptive_'+str(t) for t in [.008,.004,.002,.001,.0005]],'Adaptive tolerance','#319778')]:
    ss=[next(r for r in v if r['method']==n) for n in names]
    for ax,ykey in zip(axs,['fragment_macro_mean_px','p95_of_fragment_max_px']):
        ax.plot([r['mean_coordinate_scalars'] for r in ss],[r[ykey] for r in ss],'o-',label=label,color=color)
        for name,r in zip(names,ss):
            offset={'polyline_8':(8,-17),'bezier_2':(-9,14),'adaptive_0.002':(-22,-12),'bezier_4':(-10,-16)}.get(name,(4,5)) if ax is axs[0] else (4,5)
            ax.annotate(name.split('_',1)[1],(r['mean_coordinate_scalars'],r[ykey]),xytext=offset,textcoords='offset points',fontsize=8)
pick=next(r for r in v if r['method']==selected)
for ax,ykey,title in zip(axs,['fragment_macro_mean_px','p95_of_fragment_max_px'],['Average reconstruction error','Tail reconstruction error']):
    ax.scatter(pick['mean_coordinate_scalars'],pick[ykey],marker='*',s=170,c='#b94467',label='Adaptive with 1px floor',zorder=5)
    ax.set(xlabel='Mean coordinate scalars per visible fragment',ylabel='Error (original pixels)',title=title)
    ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('M2 | Validation only | 228 visible fragments / 20 nonempty images')
fig.savefig(OUT/'representation_tradeoff.png',dpi=180);fig.savefig(OUT/'representation_tradeoff.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for split,color in [('train','#3677ac'),('val','#d88924')]:
    ks=np.array([int(r['K']) for r in chosen if r['split']==split]);counts=np.bincount(ks,minlength=kmax+1)[1:]
    axs[0].plot(np.arange(1,kmax+1),counts/len(ks),'o-',label=split,color=color)
axs[0].set(xlabel='K per visible fragment',ylabel='Fraction',title='Selected adaptive representation');axs[0].legend();axs[0].grid(alpha=.2)
for sigma,color in [(.25,'#3677ac'),(.5,'#d88924')]:
    ss=[next(r for r in st if r['split']=='val' and r['method']==m and r['sigma_px']==sigma) for m in methods]
    x=np.arange(len(methods))+(0 if sigma==.25 else .36)
    axs[1].bar(x,[r['same_K_fraction'] for r in ss],width=.35,label=f'Normal jitter std {sigma}px',color=color)
axs[1].set_xticks(np.arange(len(methods))+.18,['rel .001','rel .002','floor 1px','fixed 2px']);axs[1].set(ylim=(0,1),ylabel='Unchanged K fraction',title='Sensitivity to annotation perturbation');axs[1].legend(fontsize=8)
fig.savefig(OUT/'segment_count_and_stability.png',dpi=180);plt.close(fig)

examples=[max([r for r in rows if r['method']=='bezier_4' and r['split']=='val'],key=lambda r:float(r['max_px'])),
          max([r for r in rows if r['method']=='adaptive_0.002'],key=lambda r:int(r['K'])),
          max(chosen,key=lambda r:int(r['K'])),
          next(r for r in chosen if r['image_id']=='snow_114_2_1' and r['fragment_id']=='c011')]
(OUT/'examples').mkdir(exist_ok=True)
for ei,r in enumerate(examples,1):
    d=docs[r['image_id']];f=next(f for i in d['instances'] for f in i['fragments'] if f['fragment_id']==r['fragment_id'])
    p=clean(f['polyline_xy']);key=r['image_id']+'/'+r['fragment_id'];im=np.asarray(Image.open(d['image_path']).convert('RGB'))
    lo=np.maximum(0,p.min(axis=0)-20);hi=np.minimum([d['width']-1,d['height']-1],p.max(axis=0)+20)
    fig,axs=plt.subplots(1,3,figsize=(12,6),layout='constrained')
    for ax,name,color in zip(axs,['polyline_16','bezier_4',selected],['#26dfee','#fa5252','#36e77a']):
        ax.imshow(im);ax.plot(p[:,0],p[:,1],color='yellow',linewidth=2,alpha=.9,label='Human polyline')
        g=geoms[key][name];q=np.asarray(g['polyline_xy']) if g['polyline_xy'] is not None else tessellate([np.asarray(c) for c in g['control_points_xy']])
        ax.plot(q[:,0],q[:,1],color=color,linewidth=1,label=name)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_aspect('equal');ax.tick_params(labelsize=7)
        rr=lookup[(r['image_id'],r['fragment_id'],name)]
        ax.set_title(f'{name}\nmax={float(rr["max_px"]):.2f}px, scalars={rr["coordinate_scalars"]}',fontsize=10)
    fig.suptitle(f'#{meta[r["image_id"]]["sample_index"]} {r["image_id"]} / {r["fragment_id"]} | yellow = human label',fontsize=11)
    fig.savefig(OUT/'examples'/f'comparison_{ei:02d}.png',dpi=150);plt.close(fig)

def fmt(x):return f'{x:.3f}'
table='\n'.join('| '+r['method']+' | '+fmt(r['mean_coordinate_scalars'])+' | '+fmt(r['fragment_macro_mean_px'])+' | '+fmt(r['p95_of_fragment_max_px'])+' | '+fmt(r['worst_max_px'])+' |' for r in v)
stab=next(r for r in st if r['split']=='val' and r['method']==selected and r['sigma_px']==.5)
status=json.loads((OUT/'run_status.json').read_text())
goldhash=json.loads((GOLD/'release_sha256.json').read_text())
integrity=all(hashlib.sha256((GOLD/p).read_bytes()).hexdigest()==h for p,h in goldhash.items())
manual=ROOT/'transmission_line_dataset_v1_20261024/review100/annotations'
source_unchanged=all(hashlib.sha256((manual/(m['image_id']+'.json')).read_bytes()).hexdigest()==m['source_sha256'] for m in manifest)
dump(OUT/'integrity_check.json',{'gold_release_hashes_match':integrity,'manual_annotations_match_release':source_unchanged,'exported_train_val_images':len(docs),'test_labels_exported':0})
assert integrity and source_unchanged
report=f'''# M2：曲线表示对比实验报告

日期：2026-10-25。状态：离线表示实验完成；未训练 Transformer。

## 结论与下一步

100 张人工标签已经重新通过格式和几何检查，第 67、76 张的回折已消除。冻结版本为 `{GOLD}`，包含 942 个图内物理实例、1018 个可见片段。gold v1 表示人工确认并经过结构检查的研究起步参考，不等于独立逐根复核全部语义。

M2 使用 64 张训练图（669 片段）和 22 张验证图（228 片段）；其中 3 张空图保留在数据集，但不参与几何均值。14 张测试图没有读取曲线几何用于本实验。共比较 15 种表示。

建议 M3A 先做 **固定 4 段 Bézier**，同时保留 **16 点折线** 对照，后续加入固定 8 段。初步自适应配置为 `容差=max(1px, 0.002×图像对角线)`，不平滑人工折线、不跨不可见间隙连接。

所选自适应表示在验证集每片段平均需要 **{pick['mean_coordinate_scalars']:.2f} 个坐标标量**，平均重建误差 **{pick['fragment_macro_mean_px']:.3f}px**，最坏片段最大误差 **{pick['worst_max_px']:.3f}px**。这是相对人工折线的表示误差，绝非 RGB 检测精度或真实导线定位精度。

仅用训练/验证统计得到：最大 K={kmax}，首版 K 容量={K_CAP}；同实例最多 {fmax} 个可见片段，F 容量={F_CAP}；单图最多 {qmax} 个物理实例，实例 query 暂设 {Q_CAP}。容量溢出必须报告，不能静默截断。片段槽数 F 与连续曲线段数 K 分开。

## 验证集量化结果

每行均对同一套人工中心线重建。平均误差是先算片段双向平均距离，再对片段等权平均。P95 列是**各片段最大偏差的第 95 分位数**，不是池化所有像素后的 P95；完整逐片段 P95 和图像等权均值在 CSV。

| 表示 | 平均坐标标量数 | 平均误差 px | 片段最大误差 P95 px | 全集最大偏差 px |
|---|---:|---:|---:|---:|
{table}

三次 Bézier 的 K 段共享端点，独立控制点数 3K+1，坐标标量数 6K+2。固定 N 点折线为 2N。这里的数量指有效标签几何参数，不是神经网络参数量；自适应模型若仍分配 K_max 槽位，不会自动节省实际推理时间或显存。

![表示误差与参数量](representation_tradeoff.png)

## 拟合与测量协议

1. 参照为冻结的人工 polyline_xy，不使用旧 Bézier 或 Mask 作几何真值。
2. 端点按 `(y,x)` 升序统一方向；在原像素尺度计算。归一化坐标分别除以 width−1、height−1。
3. 固定 N 点按弧长均匀采样；固定 K 段按原折线等弧长切分，每段端点固定、内部两控制点最小二乘拟合。
4. 拟合前以不超过 0.75px 的弧长间隔加密，并保留所有原节点。无额外平滑。
5. 自适应拟合在最大参数化残差处递归切分。该 K 是可复现的贪心标签，不能宣称全局最小段数。固定分段与自适应分段的分界选择自由度不同，本结果衡量当前编码器，不是最优拟合算法之间的证明。
6. 相邻段 C0 连续，未强制 C1。拟合端点固定，因此端点误差接近 0 是算法约束，不能当作模型能力。
7. 三次曲线细分边长不超过 0.5px。双向距离使用均匀弧长样本到目标线段的投影距离；均值/P95 不受原节点密度加权。最大值额外检查原节点和曲线细分点。
8. 对每种表示验证集误差最大的 5 个片段，使用 0.125px 曲线细分与 0.25px 评价采样复查，最大偏差变化绝对值最高 **{status['max_absolute_sampling_delta_px']:.6f}px**。它是有限样本收敛检查，不是连续曲线解析 Hausdorff 距离证明。
9. 精确线段距离与暴力距离、直线、拐角和 C0 连续性检查通过；见 self_tests.json。

## 小分辨率与段数稳定性

纯相对容差 0.002 在 213×120 图上约为 0.489px，最复杂片段需要 29 段。加入 1px 下限后降低了小图对像素锯齿的过拟合压力。分辨率明细保存在 resolution_breakdown.csv，不能把多段一定解释成真实物理弯曲复杂。

对所有训练/验证片段的原节点沿局部法向施加 0.25px、0.5px 标准差的零均值扰动，各 3 次，端点固定，使用固定随机种子。只扰动内存副本，不修改人工标签。选择配置在验证集 0.5px 扰动下 K 不变比例 **{stab['same_K_fraction']:.1%}**，平均绝对段数变化 **{stab['mean_abs_delta_K']:.3f}**。这是一种噪声敏感性实验，不是真实多人标注一致性检验。真实 K 监督仍应考虑容差附近的不确定性。

![段数与扰动稳定性](segment_count_and_stability.png)

## 密集导线和困难片段

用不同实例已标可见中心线的近邻采样距离第 5 分位数作为局部间距提示；不跨同实例断段互相充当邻线。所选配置验证集约 **{pick['quarter_neighbor_gap_exceed_fraction']:.1%}** 片段的最大拟合误差超过这一间距的四分之一。它是保守排查项，不是串线率，也不是训练精度；交叉、端部或误分实例会使该距离很小。当前容差适合起步实验，尚不能称为密集场景最终最优阈值。

固定少段的极端偏差提示，不能只看全局平均误差。失败长尾清单见 difficult_fragments_top20.csv。examples 中有困难验证片段、小分辨率高 K 和局部弯折对照图。黄色始终为人工折线，彩色为重建曲线；这些图不能证明原人工线都对应真实导线。

## 交付与复现

- `labels_train_val/`：86 张完整保留物理实例和可见断段的标签，含 16 点、固定 4 段和所选自适应表示；不包含测试标签。
- `M3_起步配置.json`：临时容差、K/F/query 容量和溢出规则。它不是已训练模型的配置最优证明。
- `per_fragment_metrics.csv`、`summary.csv`：逐片段和汇总结果，区分 train/val。
- `k_stability_trials.csv`、`sampling_convergence.csv`：扰动和数值收敛原始记录。
- `config.json`、`implementation_snapshot.py`、`finalize_snapshot.py`：环境、方法配置、代码快照。
- `integrity_check.json`：冻结版本哈希、人工原件哈希均一致。

在项目根目录以现有解释器运行 `tools/m2_representation_study.py --gold <gold目录> --out <新目录>` 可重新生成主实验；不能覆盖现有实验目录。补充分析脚本 tools/m2_finalize.py 当前绑定本轮 v3 路径，迁移复现时需修改顶部路径并使用新输出目录。

v1 是初次探索，v2 修正均值采样权重，v3 加入最小 1px 容差；正式引用此 v3 报告。没有根据测试集调整这些选择。

## 下一阶段具体执行顺序

1. 建独立训练环境并验证显卡真实前向/反向；当前没有安装训练依赖或训练模型。
2. 实现训练标签读取、归一化/逆变换和叠加检查，使用已导出的 train/val。
3. M3A 用固定 4 段起步，在 2—4 张训练图做过拟合检查。若先按可见片段预测，必须称为片段检测基线；完整物理实例模型要有 F 槽及片段匹配。
4. 正常后跑首批训练/验证，比较 16 点和固定 4/8 段；用验证集选模型，测试保持封存。
5. 再启用自适应 K；评估 K 分类误差、几何误差和复杂度，不能把离线拟合收益直接写成 Transformer 收益。

现在不需要重标其余 2032 张。100 张只适合起步、排错和小规模验证；正式泛化结论需要更独立、更充分的测试数据。Mask 来源、元数据分组和不确定区域仍需后续补齐。
'''
(OUT/'M2_实验报告.md').write_text(report,encoding='utf-8')
shutil.copy2(Path(__file__),OUT/'finalize_snapshot.py')
dump(OUT/'artifact_sha256.json',{str(p.relative_to(OUT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_sha256.json'})
print(json.dumps({'selected_validation':pick,'capacity':decision,'stability_validation_0.5':stab,'integrity':integrity,'source_unchanged':source_unchanged},ensure_ascii=True,indent=2))

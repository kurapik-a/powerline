"""Paired effects for the complete S/A/L factorial; never tunes validation thresholds."""
import csv,itertools,json
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from local_ablation import OUT,read,make_model,load_documents,LocalStore,seed
from local_model import predict_maps
from local_graph import trace_maps
from local_run import dump

METRICS=['short_recall4','empty_false_paths','empty_false_points','precision4','recall4','near_total_misses','majority_misses']
def effects(results):
    pairs=[]
    for axis,factor in enumerate('SAL'):
        for rest in itertools.product([0,1],repeat=2):
            vals=list(rest);lo=[]
            for j in range(3):lo.append(0 if j==axis else vals.pop(0))
            hi=lo.copy();hi[axis]=1
            name=lambda v:f'S{v[0]}A{v[1]}L{v[2]}'
            n0,n1=name(lo),name(hi);d0,d1=results[n0],results[n1]
            row={'factor':factor,'off':n0,'on':n1,**{k:d1[k]-d0[k] for k in METRICS}}
            row['empty_arc_length_px']=d1['focused']['empty_arc_length_px']-d0['focused']['empty_arc_length_px']
            pairs.append(row)
    return pairs

def main():
    r=read(OUT/'comparison.json');names=list(r);pairs=effects(r)
    with (OUT/'paired_effects.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    mean={k:{m:float(np.mean([p[m] for p in pairs if p['factor']==k])) for m in METRICS+['empty_arc_length_px']} for k in 'SAL'}
    dump(OUT/'factor_effects.json',{'pairs':pairs,'mean_paired_effects':mean,'note':'Single seed, descriptive paired effects; no independent replicates or significance claims.'})
    fields=['arm',*METRICS,'empty_arc_length_px','short_near_total_misses','short_majority_misses']
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for n,s in r.items():w.writerow({'arm':n,**{k:s[k] for k in METRICS},**{k:s['focused'][k] for k in fields[-3:]}})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));xx=np.arange(len(names))
    axes[0].bar(xx,[r[n]['short_recall4']*100 for n in names]);axes[0].set(ylabel='Coverage (%)',title='Short visible fragments (<120 px)',ylim=(0,100))
    axes[1].bar(xx,[r[n]['focused']['empty_arc_length_px'] for n in names]);axes[1].set(ylabel='Predicted arc length (px)',title='False line length in two empty images')
    for ax in axes:ax.set_xticks(xx,names,rotation=45,ha='right');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'factorial_comparison.png',dpi=180);plt.close(fig)
    # Every group, including failures, appears in the same predetermined cases.
    for case in ['snow_14_2_1','snow_15_2_1','20240519_063014_2_0_2_1','20240520_020214_2_0_2_1']:
        im=Image.open(OUT/names[0]/'val/overlays'/f'{case}.png');w=im.width//3;h=im.height-24
        canvas=Image.new('RGB',(4*w,((len(names)+3)//4)*(h+28)),'white');draw=ImageDraw.Draw(canvas)
        for i,n in enumerate(names):
            source=Image.open(OUT/n/'val/overlays'/f'{case}.png');x=i%4*w;y=i//4*(h+28)
            canvas.paste(source.crop((2*w,24,3*w,24+h)),(x,y+28))
            rr=next(x for x in read(OUT/n/'val/rows.json') if x['image_id']==case)
            draw.text((x+4,y+6),f'{n} | coverage {rr["gt_covered4"]/max(1,rr["gt_points"]):.1%} | false samples {rr["pred_points"]-rr["pred_correct4"]}',fill='black')
        (OUT/'case_comparisons').mkdir(exist_ok=True);canvas.save(OUT/'case_comparisons'/f'{case}.png')
    lines=['# 采样、增强、损失拆分实验报告','',
        '2026-11-08。原LocalDetector，64张训练/22张开发验证，14张test几何未读；连接完全不参与。本轮先固定计划再训练。',
        '**本轮结论：光度增强包是空图误检最一致的来源；困难采样存在交互，附加损失会牺牲短线检出。** A在4个配对中均增加空图假路径和总弧长，平均增加39段、1038.7px假线。S在3个配对增加假弧长、1个配对减少，不能归结为单向作用。L在3个配对减少假弧长、1个增加，但4个配对均降低短线覆盖（0.52—5.06个百分点），实例近全漏每对增加1—4根。',
        '当前建议保留原采样、不使用这套光度增强、原损失（000）作为检出基线；它在本轮短线覆盖81.03%、空图5段/320.1px。不是说所有增强或采样改进都无效：A仍包含gamma、亮度、对比度、噪声，尚未定位到具体子项；S仍是混合策略，未单独验证均匀短片段采样。两个附加损失也未内部拆分，本轮未触发预设追加条件。',
        'S=困难采样，A=原光度增强，L=两个附加损失一起开启；0表示保持原设置，1表示开启。8组完整因子实验，另按预设规则决定是否追加损失内部拆分。','',
        '## 一致条件','',
        '各组从同一个上轮epoch100权重开始，各100轮、6400个256px patch、800次更新；固定末轮，阈值0.35、最短路径12px不变。所有组使用同一control图像顺序和batch组成，裁剪/光度参数按(epoch,image)复用上一轮记录。相同S/A、不同L的RGB流hash逐项相同；没有因增强开关改变后续裁剪随机序列。',
        '111组图像顺序被统一，与上一轮hard_training不同，不能将两次结果差异解释为新增模块；本轮使用重新训练的000和111作对照。','',
        '## 短线与空图结果','',
        '|组|短线覆盖↑|短片段近全漏/半数漏↓|空图假路径↓|空图假线弧长px↓|全图精确率|全图覆盖|实例近全漏↓|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,s in r.items():
        z=s['focused'];lines.append(f'|{n}|{s["short_recall4"]:.2%}|{z["short_near_total_misses"]}/{z["short_majority_misses"]}|{s["empty_false_paths"]}|{z["empty_arc_length_px"]:.1f}|{s["precision4"]:.2%}|{s["recall4"]:.2%}|{s["near_total_misses"]}|')
    lines+=['','短片段为34条人工可见片段、长度<120px；近全漏覆盖<10%，半数漏覆盖<50%并包含前者。4px邻近可能由邻线顶替，不检查身份，不能称为逐根准确率。空图假路径是未连接的局部路径，弧长可避免仅条数受碎片化影响。','',
        '## 每因素四个配对（on−off）','',
        '|因素|配对|短线覆盖变化/百分点|空图假路径变化|空图假弧长变化px|','|---|---|---:|---:|---:|']
    for p in pairs:lines.append(f'|{p["factor"]}|{p["off"]}→{p["on"]}|{100*p["short_recall4"]:+.2f}|{p["empty_false_paths"]:+d}|{p["empty_arc_length_px"]:+.1f}|')
    lines+=['','四配对平均效应（只是描述统计，不是独立重复或显著性检验）：']
    for k,v in mean.items():lines.append(f'- {k}：短线覆盖{100*v["short_recall4"]:+.2f}个百分点，空图假路径{v["empty_false_paths"]:+.2f}、假线弧长{v["empty_arc_length_px"]:+.1f}px。')
    lines+=['','## 两张空图分别统计','', '|组|图像|假路径|假弧长px|','|---|---|---:|---:|']
    for n,s in r.items():
        for e in s['focused']['empty_images']:lines.append(f'|{n}|{e["image_id"]}|{e["paths"]}|{e["arc_length_px"]:.1f}|')
    decision=read(OUT/'conditional_decision.json')
    lines+=['','## 预设追加损失拆分','',f'是否触发：{decision["triggered"]}；L开关的4个空图假采样点差值为{decision["loss_paired_empty_point_differences"]}。判定在实验前固定，未按结果追逐更好模型。']
    if decision['triggered']:
        lines+=['S=A=1下，110为均不附加、bg_only只加背景项、pos_only只加正线项、111两项都加；四组共同预算、输入与模型。']
    lines+=['','## 边界与保存内容','',
        '单种子、22张反复开发val、只有2张空图。因子影响可能依赖背景类型与组合，不能推广为真实误检概率；不把均值掩盖配对方向反转。所有预测、失败与参数保留。',
        '本轮000重训不是上一轮control的逐位复现：首步全部loss/梯度统计相同，第一轮平均loss差约0.000003，后续出现轨迹差异；旧control短线78.34%、空图7段，本轮000短线81.03%、空图5段。训练未强制CUDA逐位确定性，因此小幅差异不可作强因果结论；repeat_baseline_diagnostic.json保存证据。所有因子配对使用本轮重训结果，未把旧control当本轮基准。',
        '权重、100轮日志、逐组train_summary、input_plans、源代码/环境与文件hash保存；每组22张overlay和预测。paired_effects.csv及factor_effects.json给出完整配对，summary.csv为汇总，case_comparisons含预先指定困难图全部组。398文件前后hash一致；不改人工标签、冻结数据或test。','']
    (OUT/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'mean_effects':mean,'results':{n:{k:s[k] for k in METRICS} for n,s in r.items()}},ensure_ascii=False,indent=2))

def verify():
    seed();docs,_=load_documents();store=LocalStore(docs,OUT/'target_cache');checks=[]
    for name in read(OUT/'comparison.json'):
        m=make_model('control');m.load_state_dict(torch.load(OUT/name/'model.pt',weights_only=True))
        for d in [docs['val'][0],next(d for d in docs['val'] if not d['instances'])]:
            maps=predict_maps(m,store.get(d)['rgb']);assert all(np.isfinite(v).all() for v in maps.values());paths,_=trace_maps(maps)
            saved=read(OUT/name/'val/predictions'/f"{d['image_id']}.json");assert len(saved)==len(paths)
            for p,q in zip(paths,saved):assert np.allclose(p,q,atol=1e-5)
            checks.append([name,d['image_id']])
        del m;torch.cuda.empty_cache()
    dump(OUT/'reload_verification.json',{'predictions_reproduced':True,'checked':checks})
if __name__=='__main__':main();verify()

"""Audit and full-pool pilot report with complete saved-result comparison."""
from fullmask_run import OUT,read,set_seed
from local_data import load_documents,LocalStore
from local_model import LocalDetector,predict_maps
from local_graph import trace_maps
from local_run import dump
from data import ROOT
import numpy as np,torch,json,csv
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    baseline=ROOT/'experiments/b0_freeze_20261109/seed0_a';paths={'B0':baseline/'val','small_mask_control':OUT/'small_mask_control/val','full_mask':OUT/'full_mask/val'}
    results={'B0':read(baseline/'final_summary.json'),**read(OUT/'comparison.json')};audit=read(OUT/'mask_audit_summary.json');rows=read(OUT/'audit_rows.json');usage=read(OUT/'training_usage.json')
    rr={k:read(v/'rows.json') for k,v in paths.items()};table=[]
    for i,r in enumerate(rr['B0']):
        row={'image_id':r['image_id']}
        for name in paths:
            q=rr[name][i];assert q['image_id']==r['image_id'];row[name+'_coverage4']=q['gt_covered4']/max(1,q['gt_points']);row[name+'_false_points']=q['pred_points']-q['pred_correct4']
        table.append(row)
    with (OUT/'per_image_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    fig,axes=plt.subplots(1,3,figsize=(12,4));names=list(results);xx=np.arange(3)
    for ax,key,title,scale in zip(axes,['short_recall4','precision4','empty_false_paths'],['Short-line coverage (%)','Local precision at 4 px (%)','False paths in 2 empty images'],[100,100,1]):
        ax.bar(xx,[results[n][key]*scale for n in names]);ax.set_xticks(xx,['B0','64-mask control','1490-mask pool'],rotation=15);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        if scale==100:ax.set_ylim(0,100)
    fig.tight_layout();fig.savefig(OUT/'data_scale_comparison.png',dpi=180);plt.close(fig)
    for case in ['20240519_063014_2_0_2_1','1854_20240520_050214_2_0_2_1','20240519_032001_2_0_2_1','snow_14_2_1','snow_15_2_1']:
        im=Image.open(paths['B0']/'overlays'/f'{case}.png');w=im.width//3;h=im.height-24;canvas=Image.new('RGB',(3*w,h+28),'white');draw=ImageDraw.Draw(canvas)
        for k,name in enumerate(names):
            source=Image.open(paths[name]/'overlays'/f'{case}.png');canvas.paste(source.crop((2*w,24,3*w,24+h)),(k*w,28));draw.text((k*w+5,5),name,fill='black')
        d=OUT/'case_comparisons';d.mkdir(exist_ok=True);canvas.save(d/f'{case}.png')
    widths=[r['foreground_pixels']/max(1,r['skeleton_pixels']) for r in rows if not r['empty']]
    lines=['# 全量训练池Mask审计与规模试验报告','',
        '**本轮结论：全量辅助数据有初步收益，但不足以宣称稳定改进。** 相对同预算64-Mask组，短线覆盖78.41%→79.91%、实例近全漏5→3、两空图假路径18→14、假弧长627.1→398.9px；整体点精确率95.85%→95.29%有所下降。最弱光032001三组仍全部漏检。只是seed0、5轮辅助预训练的规模试验，需多seed与标签质量复核。',
        '## 审计范围与结论','',
        f'只审计原train1492张。全部图像/Mask可解码、尺寸匹配，Mask只含0/1；3张空Mask、107张历史同图异标冲突、113张前景面积>10%需关注宽标签。未发现train内部完全重复RGB；既有近重复group不跨train/val/test。没有进行test几何读取。',
        f'面积/骨架像素数形成的近似涂画宽度中位数{np.median(widths):.2f}px、95分位{np.quantile(widths,.95):.2f}px，并非物理导线宽度。抽查随机24、高前景12、低前景12和全部3空Mask缩略图：主体标签沿导线分布，存在较宽描画和弱光不确定区间。该抽查不能替代1492张独立人工验收。',
        f'64张已有人工train中心线的{audit["crosscheck"]["manual_points"]}个采样点中，{audit["manual_coverage2"]:.3%}距原Mask不超过2px；Mask骨架点{audit["skeleton_near_manual4"]:.3%}距人工中心线不超过4px。原Mask较宽、人工标签来自相同图像复核流程，这些只是几何一致性，不能推出全量漏标率或错标率为零。其余1428张没有精确人工真值，漏线/错标数量只能标疑似，不能编造统计。',
        '原Mask来源仍未确认。107张冲突各与备份比较：IoU中位0.663，14张<0.5；已查看差异最大的6张，覆盖范围、线段数和宽度有明显分歧，建筑和暗弱区域须重点复核。不能认定选定版或备份版一定正确；保留原件并按预先方案赋0.5权重。冲突补查在训练进行中完成，未中途更换标签或改权重，结果应按含噪辅助监督解释。',
        '','## 空图处理','',
        '三空Mask中，20240520_092900_1_0_2_1已有人工作为空目标，可用；另外两张原Mask空但RGB是否确无目标尚未核验，暂缓强背景监督，不自动补线或改标签。',
        '暂缓ID：'+', '.join(usage['deferred_empty_ids'])+'。因此原1492张全量审计后，本轮监督使用1490张，而不是宣称1492全部有可靠标签。',
        '','## 训练与公平对照','',
        '结构保持LocalDetector不变。Mask→骨架→sigma1.25热响应仅作为auto_suggested辅助监督；分叉邻域屏蔽，不构造实例ID、不用该标签监督方向/偏移/关联。先做5轮全池辅助预训练（1490图×5=7450次呈现，935次更新尝试），再64人工线迹精调100+100轮、1600次更新尝试。',
        '64-Mask控制组只使用原人工train64对应的原Mask，但辅助阶段更新数、呈现数、批大小与全池相同；两组从相同ImageNet+seed0新头开始、精调使用同一裁剪计划。B0没有额外935步，仅作原参考；full对small才用于分析更多图像的效应。',
        '无光度增强、无附加模型模块、严格确定性、原阈值0.35/最短12px、固定末轮，无val选模。原val320/test320不进入训练；只在训练完成后用22张人工开发val评价。',
        '','## 实际结果','',
        '|方法|4px精确率|4px覆盖|短线覆盖|近全漏/<半覆盖实例|空图假路径/弧长px|','|---|---:|---:|---:|---:|---:|']
    for name,s in results.items():lines.append(f'|{name}|{s["precision4"]:.2%}|{s["recall4"]:.2%}|{s["short_recall4"]:.2%}|{s["near_total_misses"]}/{s["majority_misses"]}|{s["empty_false_paths"]}/{s["focused"]["empty_arc_length_px"]:.1f}|')
    a,b=results['small_mask_control'],results['full_mask']
    lines+=['',f'full相对等更新small：短线覆盖{100*(b["short_recall4"]-a["short_recall4"]):+.2f}个百分点，精确率{100*(b["precision4"]-a["precision4"]):+.2f}个百分点，覆盖{100*(b["recall4"]-a["recall4"]):+.2f}个百分点；空图假弧长{b["focused"]["empty_arc_length_px"]-a["focused"]["empty_arc_length_px"]:+.1f}px。不能只挑有利项。',
        '','## 预算与可复核性','']
    for n in ['small_mask_control','full_mask']:
        s=read(OUT/n/'train_summary.json');lines.append(f'- {n}：辅助更新尝试{s["pretrain_updates"]}、AMP跳步{s["pretrain_skips"]}；精调尝试{s["fine_updates"]}、跳步{s["fine_skips"]}；训练耗时{s["total_training_seconds"]:.1f}s。')
    lines+=['','## 限制与后续判断','',
        '这是seed0的预定预算规模试验，全池仅辅助学习5次/图，不是已验证收敛的最终全量多seed成绩。自动骨架含标签噪声与偏差；假线与短线表现必须同时考虑，不能把变化都归因结构。位置覆盖可能由邻线顶替，不等于逐根实例正确率；两张空图只是有限诊断。',
        '所有1492训练图/Mask及398人工保护文件前后hash一致；全部清单、权重、输入日志、源码与环境保留。各组22图预测/overlay和逐图对照完整保存。未对val/test生成训练标签。','']
    (OUT/'审计与规模实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({n:{k:s[k] for k in ['precision4','recall4','short_recall4','empty_false_paths','near_total_misses']} for n,s in results.items()},indent=2))
def verify():
    set_seed(0);docs,_=load_documents();manual=LocalStore(docs,OUT/'manual_targets');checks=[]
    for name in ['small_mask_control','full_mask']:
        m=LocalDetector(False).cuda();m.load_state_dict(torch.load(OUT/name/'fine_phase2.pt',weights_only=True))
        for d in [docs['val'][0],next(d for d in docs['val'] if not d['instances'])]:
            maps=predict_maps(m,manual.get(d)['rgb']);assert all(np.isfinite(v).all() for v in maps.values());p,_=trace_maps(maps)
            q=read(OUT/name/'val/predictions'/f"{d['image_id']}.json");assert len(p)==len(q)
            for a,b in zip(p,q):assert np.allclose(a,b,atol=1e-5)
            checks.append([name,d['image_id']])
        del m;torch.cuda.empty_cache()
    dump(OUT/'reload_verification.json',{'all_passed':True,'checked':checks})
if __name__=='__main__':main();verify()

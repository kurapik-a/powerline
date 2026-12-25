"""Report the prespecified detector-only ablation, including regressions."""
import json,csv
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from local_focus import OUT,BASE,make_model,load_documents,LocalStore,predict_maps,trace_maps,seed
from local_run import dump
from data import sha256
import torch

ARMS=['baseline','control','hard_training','contrast_model']
CASES=['20240519_063014_2_0_2_1','1854_20240520_050214_2_0_2_1','20240520_020214_2_0_2_1','20240519_032001_2_0_2_1','snow_14_2_1','snow_15_2_1']
def folder(a):return OUT/a if a=='baseline' else OUT/a/'val'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    summaries={a:read(folder(a)/'summary.json') for a in ARMS};rows={a:read(folder(a)/'rows.json') for a in ARMS}
    compare=[]
    for i,r in enumerate(rows['baseline']):
        entry={'image_id':r['image_id']}
        for arm in ARMS:
            v=rows[arm][i];assert v['image_id']==r['image_id']
            entry.update({arm+'_recall4':v['gt_covered4']/max(1,v['gt_points']),arm+'_precision4':v['pred_correct4']/max(1,v['pred_points']),
                          arm+'_false_points':v['pred_points']-v['pred_correct4'],arm+'_near_total_misses':sum(x<.1 for x in v['instance_coverage4'])})
        compare.append(entry)
    with (OUT/'per_image_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(compare[0]));w.writeheader();w.writerows(compare)
    dump(OUT/'comparison_complete.json',summaries)
    labels=['Previous','Continue','Hard training','+ Contrast branch'];x=np.arange(4)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for key,label in [('precision4','Precision'),('recall4','Coverage')]:axes[0].plot(x,[100*summaries[a][key] for a in ARMS],'-o',label=label)
    axes[0].set_title('Local line evidence at 4 px');axes[0].set_ylabel('%');axes[0].legend()
    axes[1].bar(x,[100*summaries[a]['short_recall4'] for a in ARMS]);axes[1].set_title('Short (<120 px) coverage');axes[1].set_ylabel('%')
    axes[2].bar(x,[summaries[a]['empty_false_points'] for a in ARMS]);axes[2].set_title('False samples in 2 empty images');axes[2].set_ylabel('Approx. 1 px spaced samples')
    for ax in axes:ax.set_xticks(x,labels,rotation=20,ha='right');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'detector_comparison.png',dpi=180);plt.close(fig)
    for case in CASES:
        im=Image.open(folder('baseline')/'overlays'/f'{case}.png');w=im.width//3;h=im.height-24
        canvas=Image.new('RGB',(2*w,2*(h+28)),'white');draw=ImageDraw.Draw(canvas)
        for i,arm in enumerate(ARMS):
            source=Image.open(folder(arm)/'overlays'/f'{case}.png');col=i%2;row=i//2
            canvas.paste(source.crop((2*w,24,3*w,24+h)),(col*w,row*(h+28)+28))
            rr=next(r for r in rows[arm] if r['image_id']==case)
            text=f'{labels[i]} | coverage {rr["gt_covered4"]/max(1,rr["gt_points"]):.1%} | false samples {rr["pred_points"]-rr["pred_correct4"]}'
            draw.text((col*w+5,row*(h+28)+6),text,fill='black')
        (OUT/'case_comparisons').mkdir(exist_ok=True);canvas.save(OUT/'case_comparisons'/f'{case}.png')
    lines=['# 建筑、短线、弱光和背景误检专项实验报告','',
        '2026-11-08。三组等预算训练已完成。连接不参与本轮评估；评价检测到的局部路径。原图/标签/划分不变，14测试图未读取几何。','',
        '## 原因诊断','',
        '1. 弱光032001平均响应0.00486、建筑063014一根短线0.01455，均远低于固定0.35阈值；属于前端无足够响应。',
        '2. 去掉12px路径过滤仅补回678/87997个真值采样点（0.77个百分点），弱光例仍完全漏检，因此不靠放宽后处理解决。',
        '3. 原正线采样按像素，长线优先；原背景损失由大量易背景平均。是否为原因，通过困难训练对照检验；不能从代码直接证明因果。',
        '4. 新模型增加9/31px局部标准化对比度输入及1/3/7膨胀上下文残差，目标为增强弱局部线证据；也可能增强背景纹理，所以必须观察误检。','',
        '## 三组对照','',
        '共同从上轮epoch100开始，各再训练100轮、6400个256px训练裁剪、batch8、800步；固定末轮评价，无验证选模或阈值搜索。control维持原模型与训练；hard_training改为均匀片段/训练漏点/训练难背景/随机各25%采样，加困难背景和实例均衡正线损失、温和光度增强；contrast_model仅在hard_training上新增局部对比度与上下文分支。',
        '两组困难训练的裁剪和增强参数序列哈希完全一致。训练策略包含多项改动，不能拆解成每项单独收益。baseline是上轮权重，预算比本轮少100轮。','',
        '|方法|4px点精确率|4px线覆盖|2px线覆盖|短片段覆盖|几乎全漏/<半覆盖实例|空图假路径/假采样点|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        s=summaries[a];lines.append(f'|{a}|{s["precision4"]:.2%}|{s["recall4"]:.2%}|{s["recall2"]:.2%}|{s["short_recall4"]:.2%}|{s["near_total_misses"]}/{s["majority_misses"]}|{s["empty_false_paths"]}/{s["empty_false_points"]}|')
    lines+=['','注：短片段为人工连续可见片段长度<120px（34条）；几乎全漏指某实例任意预测4px覆盖<10%，<半覆盖含前者。距离指标可能由邻线顶替，不检查身份，不能当逐根准确率。假采样点含每条路径端点，并非精确弧长。空图路径数不同于上轮连接后的实例数，不能直接与上轮12实例混比。','',
        '## 已知困难例（开发诊断，非独立场景子集）','',
        '|图像|baseline覆盖|control覆盖|hard_training覆盖|contrast_model覆盖|','|---|---:|---:|---:|---:|']
    for case in CASES[:4]:
        r=next(r for r in compare if r['image_id']==case);lines.append('|'+case+'|'+ '|'.join(f'{r[a+"_recall4"]:.2%}' for a in ARMS)+'|')
    b,c,h,m=(summaries[a] for a in ARMS)
    lines+=['','## 对照解释','',
        f'原模型只继续训练：相对baseline覆盖变化{100*(c["recall4"]-b["recall4"]):+.2f}个百分点，精确率{100*(c["precision4"]-b["precision4"]):+.2f}个百分点。',
        f'困难训练相对同预算control：覆盖{100*(h["recall4"]-c["recall4"]):+.2f}、精确率{100*(h["precision4"]-c["precision4"]):+.2f}、短线覆盖{100*(h["short_recall4"]-c["short_recall4"]):+.2f}个百分点。',
        f'新增模型分支相对同训练hard_training：覆盖{100*(m["recall4"]-h["recall4"]):+.2f}、精确率{100*(m["precision4"]-h["precision4"]):+.2f}、短线覆盖{100*(m["short_recall4"]-h["short_recall4"]):+.2f}个百分点。必须同时看退化项，不能将全部相对旧模型的收益归因于新分支。','',
        '单种子、重复开发的22图val，不是独立泛化证明。弱光例噪声/曝光可能改变全局亮度，不使用均值亮度分组替代人工场景属性。所有人工标签只读，本轮没有判定困难样本标签一定正确或可见，也没有自动删标签。','',
        '## 复核与产物','',
        '正式训练前新分支初始输出与旧模型最大差0，新增分支梯度非零，空目标loss有限，原RGB未改。排错前两次均在训练前停止，详见运行前排错记录。',
        '训练前后398个受保护文件hash一致；三个train_summary.json保存有效更新/跳步/参数数/时间。全部模型、每轮输入参数、history、config、源码快照、train困难位置与manifest已保存。',
        '`comparison_complete.json`、`per_image_comparison.csv`、`detector_comparison.png`保存完整指标；各分支val/overlays各22图，case_comparisons为预先指定困难例四组并排。黄色人工，青色预测；没有连接补线。','']
    (OUT/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({a:{k:summaries[a][k] for k in ['precision4','recall4','short_recall4','near_total_misses','majority_misses','empty_false_points']} for a in ARMS},indent=2))

def verify():
    seed();docs,_=load_documents();store=LocalStore(docs,OUT/'target_cache');checked=[]
    for arm in ARMS[1:]:
        model=make_model(arm);model.load_state_dict(torch.load(OUT/arm/'model.pt',weights_only=True))
        for d in [docs['val'][0],next(d for d in docs['val'] if not d['instances'])]:
            maps=predict_maps(model,store.get(d)['rgb']);assert all(np.isfinite(v).all() for v in maps.values());paths,_=trace_maps(maps)
            saved=read(folder(arm)/'predictions'/f"{d['image_id']}.json");assert len(paths)==len(saved)
            for p,q in zip(paths,saved):assert np.allclose(p,q,atol=1e-5)
            checked.append([arm,d['image_id']])
        del model;torch.cuda.empty_cache()
    dump(OUT/'reload_verification.json',{'checked':checked,'predictions_reproduced':True})
if __name__=='__main__':main();verify()

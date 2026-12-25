"""Generate comparison tables/figures from completed, saved experiment outputs."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from data import ROOT,sha256
from train import dump,protected_hashes


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def records(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]


def main():
    root=ROOT/'experiments/m3a_baseline64_20261025'
    runs=[('固定4段 Bézier','Bezier-4',root/'bezier4_seed0'),('16点折线','Polyline-16',root/'polyline16_seed0')]
    configs=[read(p/'config.json') for _,_,p in runs]
    shared={k:v for k,v in configs[0].items() if k not in ('representation','started_beijing')}
    assert shared=={k:v for k,v in configs[1].items() if k not in ('representation','started_beijing')}
    logs=[records(p/'training.jsonl') for _,_,p in runs]
    assert [x['image_id'] for x in logs[0]]==[x['image_id'] for x in logs[1]]
    checks={'same_configuration_except_representation_and_start_time':True,'same_training_order':True,'runs':{}}
    rows=[];image_rows=[];histories=[]
    initial=torch.load(ROOT/'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth',weights_only=True)['conv1.weight']
    for index,(label,english,path) in enumerate(runs):
        h=records(path/'epoch_history.jsonl');histories.append(h)
        assert len(h)==100 and len(logs[index])==6400
        val=[r for r in h if 'val_loss' in r];selected=min(val,key=lambda r:r['val_loss'])
        best=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        last=torch.load(path/'last.pt',map_location='cpu',weights_only=True)
        assert best['epoch']==selected['epoch'] and last['epoch']==100
        before=read(path/'protected_hashes_before.json');assert before==protected_hashes()
        manifest=read(path/'manifest.json')
        train_ids={r['image_id'] for r in manifest if r['split']=='train'};val_ids={r['image_id'] for r in manifest if r['split']=='val'}
        assert len(train_ids)==64 and len(val_ids)==22 and train_ids.isdisjoint(val_ids)
        assert {r['image_id'] for r in logs[index]}==train_ids
        assert all(sum(r['image_id']==i for r in logs[index])==100 for i in train_ids)
        delta=float((last['model']['backbone.conv1.weight']-initial).norm().detach())
        assert delta>0
        checks['runs'][english]={'best_epoch':best['epoch'],'best_val_loss':selected['val_loss'],
            'last_val_loss':h[-1]['val_loss'],'last_train_epoch_loss':h[-1]['train_loss'],
            'train_presentations':6400,'optimizer_updates':sum(r['optimizer_update'] for r in logs[index]),
            'skipped_updates':[{'epoch':r['epoch'],'step':r['step'],'image_id':r['image_id']} for r in logs[index] if not r['optimizer_update']],
            'training_only_train_ids':True,'every_train_image_seen_100_times':True,'protected_hashes_unchanged':True,
            'backbone_conv1_weight_change_l2':delta,'best_checkpoint_sha256':sha256(path/'best.pt'),'last_checkpoint_sha256':sha256(path/'last.pt')}
        for ckpt,epoch in [('best',best['epoch']),('last',100)]:
            ev=read(path/f'evaluation_{ckpt}/summary.json')
            for split in ['train','val']:
                s=ev[split]
                for tolerance in ['2','4','8']:
                    for level in ['instance','fragment']:
                        rows.append({'model':english,'checkpoint':ckpt,'epoch':epoch,'split':split,'tolerance_px':int(tolerance),'level':level,
                                     **s['detection'][tolerance][level],
                                     'ungated_fragment_mean_px':s['ungated_matched_fragment_mean_px'],
                                     'empty_image_false_positive_instances':s['empty_image_false_positive_instances']})
                per=read(path/f'evaluation_{ckpt}'/split/'per_image_metrics.json')
                for r in per:
                    image_rows.append({'model':english,'checkpoint':ckpt,'split':split,'image_id':r['image_id'],
                         **r['detection']['4']['instance'],'gt_fragments':r['fragments_gt'],'pred_fragments':r['fragments_pred'],
                         'empty_pred_instances':r['empty_pred_instances'],'ungated_fragment_mean_px':r['ungated_mean_px']})
        status=read(path/'status.json');status['status']='complete';status['evaluations']=['evaluation_best','evaluation_last'];dump(path/'status.json',status)
    for name,data in [('comparison.csv',rows),('per_image_comparison_4px.csv',image_rows)]:
        with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    core=['model.py','data.py','loss.py','full_train.py']
    checks['training_source_identical']={name:sha256(runs[0][2]/'source'/name)==sha256(runs[1][2]/'source'/name) for name in core}
    assert all(checks['training_source_identical'].values())
    checks['evaluation_source_identical']={name:sha256(runs[0][2]/'evaluation_best/source'/name)==sha256(runs[1][2]/'evaluation_best/source'/name)
                                           for name in ['full_evaluate.py','detection_metrics.py','infer.py']}
    assert all(checks['evaluation_source_identical'].values())
    dump(root/'experiment_audit.json',checks)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for index,(_,english,_) in enumerate(runs):
        h=histories[index];v=[r for r in h if 'val_loss' in r]
        ax[0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h],label=english+' train')
        ax[0].plot([r['epoch'] for r in v],[r['val_loss'] for r in v],'--',label=english+' val')
        r=checks['runs'][english];ax[0].scatter([r['best_epoch']],[r['best_val_loss']],s=55)
        for ckpt,style in [('best','-'),('last','--')]:
            points=[r for r in rows if r['model']==english and r['checkpoint']==ckpt and r['split']=='val' and r['level']=='instance']
            ax[1].plot([r['tolerance_px'] for r in points],[100*r['f1'] for r in points],style,marker='o',label=english+' '+ckpt)
    ax[0].set(xlabel='Epoch',ylabel='Image-mean objective',title='Train / validation loss (selection: val minimum)');ax[0].legend(fontsize=8)
    ax[1].set(xlabel='Mean distance tolerance (px)',ylabel='Validation instance F1 (%)',title='Additional p95 and endpoint constraints apply',xticks=[2,4,8]);ax[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/'training_and_validation.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(4);width=.35
    combos=[(english,ckpt) for _,english,_ in runs for ckpt in ['best','last']]
    for index,split in enumerate(['train','val']):
        vals=[100*next(r['f1'] for r in rows if r['model']==e and r['checkpoint']==c and r['split']==split and r['level']=='instance' and r['tolerance_px']==4) for e,c in combos]
        bars=ax.bar(x+(index-.5)*width,vals,width,label=split)
        ax.bar_label(bars,fmt='%.1f',fontsize=9)
    ax.set(xticks=x,xticklabels=[e+'\n'+c for e,c in combos],ylabel='Instance F1 at 4px (%)',ylim=(0,100),title='Training / validation gap; best means lowest validation loss')
    ax.legend();fig.tight_layout();fig.savefig(root/'generalization_gap.png',dpi=170);plt.close(fig)
    lines=['# M3A：64张训练 / 22张验证固定表示基线报告','',
        '报告完成：2026-10-26（北京时间）。实验沿用创建时的20261025目录名。两种模型各100轮已运行完毕，最佳与末轮权重、训练/验证评估、原始预测与可视化已保存。测试14张未用于训练、选模或评估。','',
        '## 核心结论','',
        '本轮证明完整训练和验证流程可复现运行，但当前轻量基线的严格定位与泛化效果较弱，尚不适合直接进入自适应段数的优劣论证。四图过拟合成功不能外推到64/22任务。主要结果按预先固定的“最低验证总损失”选择权重；末轮结果作为补充诊断，未回头替换选模规则。','',
        '## 4像素联合匹配结果','',
        '合格片段需同时满足：双向平均距离≤4px、距离P95≤8px、最大端点误差≤8px。完整物理实例还要求有效片段数相同，所有片段一一匹配成功。P/R/F1为全体图像计数汇总的micro值。','',
        '| 表示 | 权重/轮次 | 集合 | 实例 TP/FP/FN | Precision | Recall | F1 |',
        '|---|---|---|---|---:|---:|---:|']
    for r in rows:
        if r['level']=='instance' and r['tolerance_px']==4:
            lines.append(f"| {r['model']} | {r['checkpoint']} / {r['epoch']} | {r['split']} | {r['tp']}/{r['fp']}/{r['fn']} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} |")
    lines+=['','## 验证集阈值与片段对照','','| 表示 | 权重 | 容差 | 实例F1 | 片段F1 |','|---|---|---:|---:|---:|']
    for r in rows:
        if r['level']=='instance' and r['split']=='val':
            f=next(x for x in rows if x['model']==r['model'] and x['checkpoint']==r['checkpoint'] and x['split']=='val' and x['level']=='fragment' and x['tolerance_px']==r['tolerance_px'])
            lines.append(f"| {r['model']} | {r['checkpoint']} | {r['tolerance_px']}px | {r['f1']:.2%} | {f['f1']:.2%} |")
    lines+=['','2/4/8px都是本轮训练前固定的工程定位容差，不保证小于相邻线间距。它们不是AP或论文最终容差。宽阈值也不能把正确数量、近邻串线和物理身份混为一谈。',
            '', '验证集2张空图上的实例误检：Bézier best为28个、last为17个；折线best为38个、last为17个。该项表明空图泛化仍不足。',
            '','## 训练配置与选模','','- 数据保持64/22/14划分；train有611实例/669可见片段及1张空图，val有218实例/228可见片段及2张空图。M2标签只读。',
            '- 两种模型都从同一ImageNet ResNet18初始化，不加载四图权重。骨干参与微调，BN运行统计固定；stride16/32多尺度特征、128维3层8头解码器、64实例query、每实例5片段槽。',
            '- 原分辨率，只向右下补边；无数据增强。batch=1，每轮洗牌顺序在两种表示间完全一致。100轮，每张训练图出现100次，共6400次前向/反向尝试。',
            '- AdamW，头学习率3e-4、骨干3e-5，5轮warmup后余弦下降到10%，weight_decay=1e-4，梯度裁剪1，AMP初始缩放1024。',
            '- 实例和片段匹配、曲线采样/端点/辅助控制点损失沿用四图工程，几何损失用FP32；固定Bézier共享端点保证C0，内部控制点不裁剪。',
            '- 每5轮在22张val计算逐图平均总损失，只读且无梯度；最低值选best.pt，平局取较早轮。last.pt保存第100轮模型、优化器和随机状态。推理均为FP32 RGB输入，两个置信度固定0.5，无阈值搜索、NMS或标签输入。',
            '- 检出评估采用独立于训练匹配的最大数量一对一匹配；无有效片段但实例置信度达标的query计为实例FP。片段指标忽略父实例身份，完整实例指标严格要求分组正确。','']
    for label,english,path in runs:
        c=checks['runs'][english]
        lines.append(f"- {label}：最佳第{c['best_epoch']}轮，验证损失{c['best_val_loss']:.6f}；末轮训练损失{c['last_train_epoch_loss']:.6f}、验证损失{c['last_val_loss']:.6f}。有效更新{c['optimizer_updates']}次，AMP跳步{len(c['skipped_updates'])}次；跳步细节见experiment_audit.json。")
    lines+=['','## 误差解释与局限','',
        '- 验证损失最优并不等价于检测F1最优。本次保留既定选模规则，同时展示末轮作为诊断；后续可预先改成以检出指标选模，不能把本次best名称解释为所有指标最优。',
        '- 后期训练损失显著下降而验证损失反弹，且训练/验证F1存在明显差距，提示过拟合和定位泛化不足。验证空图上的预测也计入FP。',
        '- 未设阈值的片段匹配误差另存JSON/CSV，仅用于排错：它忽略父实例身份并排除未匹配项，不能代替检测精度。TP条件下的低几何误差也存在筛选效应。',
        '- 4px内可接受片段中的误合并/错拆分提示保存在association_at4px字段。低召回下计数为0不能证明没有关联错误。',
        '- 仅单随机种子、小样本、现有划分；缺少可靠机位/序列元数据，不能宣称跨机位严格独立测试或统计显著差异。测试14张仍封存。',
        '- 同预算指相同100轮与6400个图像呈现；AMP跳步可能使有效更新略不同，已逐次记录。运行计时包含验证与保存，不作严谨速度对比。',
        '','## 检查与证据','',
        '- preflight.json：完整64/22读取，真实5片段实例和空图反向通过；验证前后模型/BN状态完全一致。',
        '- metric_self_tests.json：重复、遗漏、反向、5片段排列、误合并、错拆分、距离阈值、端点不足、空预测等检查通过。',
        '- metric_regression_checks.json：上一轮四图模型在新4px指标下两者都是17/17实例、18/18片段；标签自匹配oracle在val上为218/218、228/228（只验证指标实现，不是模型成绩）。',
        '- checkpoint_validation_recheck.json：两个best权重重载后AMP验证损失与原日志完全一致；另记录FP32验证损失，评估预测统一采用FP32。',
        '- experiment_audit.json：两次训练核心源码/配置/顺序一致；每张训练图100次、val不进入训练日志；骨干权重实际发生变化；原人工标签/gold/M2导出398个文件哈希未变。',
        '- evaluation_best/与evaluation_last/：train和val汇总、逐图匹配、原始预测及22张val叠加图；同名source记录评估源码。','',
        '## 曲线与可视化','',
        '![训练验证曲线](training_and_validation.png)','',
        '![训练验证差距](generalization_gap.png)','',
        '以下为固定的验证样例，展示多线定位与空图误检；完整22张图均保留，未只挑成功图。','',
        '![Bézier多线验证样例](bezier4_seed0/evaluation_best/val/overlays/1716_20240520_090101_1_0_2_1.png)','',
        '![Bézier空图验证样例](bezier4_seed0/evaluation_best/val/overlays/snow_14_2_1.png)','',
        '![折线多线验证样例](polyline16_seed0/evaluation_best/val/overlays/1716_20240520_090101_1_0_2_1.png)','',
        '## 交付与下一步','',
        '目录：`D:/DeepLearning/paper_work/experiments/m3a_baseline64_20261025/`。comparison.csv提供所有模型/权重/集合/容差的检出结果；per_image_comparison_4px.csv提供逐图结果。工程入口为full_train.py、full_evaluate.py，配置为configs/baseline64.json，命令见README。',
        '',
        '建议先修正固定表示基线的验证选模与置信度校准，检查细线特征分辨率、重复输出和空图泛化，使用固定验证协议作小规模消融，再决定是否扩充训练数据。尚不应把本次结果包装为可用的预标注器或自适应段数优势。当前不要求重标剩余数据，也不读取测试集调参。']
    (root/'M3A_64训练22验证_基线对照报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

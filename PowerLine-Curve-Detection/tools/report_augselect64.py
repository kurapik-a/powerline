"""Audit and report augmentation/selection pilot without modifying previous runs."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from data import ROOT,sha256
from train import dump,protected_hashes


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def logs(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]


def main():
    root=ROOT/'experiments/m3a_augselect64_20261026';old=ROOT/'experiments/m3a_baseline64_20261025'
    names=[('bezier4_seed0','Bezier-4','固定4段Bézier'),('polyline16_seed0','Polyline-16','16点折线')]
    audit={'runs':{}};rows=[];per_image=[];paired=[];histories={};configs=[];all_logs=[]
    for dirname,english,chinese in names:
        run=root/dirname;baseline=old/dirname
        cfg=read(run/'config.json');configs.append(cfg)
        assert read(run/'manifest.json')==read(baseline/'manifest.json'),'Dataset/image/label manifest changed'
        h=logs(run/'epoch_history.jsonl');training=logs(run/'training.jsonl');all_logs.append(training);histories[english]=h
        assert len(h)==100 and len(training)==6400
        assert all(r['image_id']==o['image_id'] for r,o in zip(training,logs(baseline/'training.jsonl')))
        assert read(run/'protected_hashes_before.json')==protected_hashes()
        candidates=[r for r in h if 'val_instance_f1_4px' in r];assert len(candidates)==20
        chosen=max(candidates,key=lambda r:(r['val_instance_f1_4px'],r['val_instance_f1_8px'],-r['val_loss']))
        loss_chosen=min(candidates,key=lambda r:r['val_loss'])
        best=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        best_loss=torch.load(run/'best_loss.pt',map_location='cpu',weights_only=True)
        assert best['epoch']==chosen['epoch'] and best_loss['epoch']==loss_chosen['epoch']
        assert len(list((run/'checkpoints').glob('epoch*.pt')))==20
        state=read(run/'status.json')
        unchanged={f:sha256(run/'source'/f)==sha256(baseline/'source'/f) for f in ['model.py','data.py','loss.py']}
        unchanged['detection_metrics.py']=sha256(run/'source/detection_metrics.py')==sha256(baseline/'evaluation_best/source/detection_metrics.py')
        assert all(unchanged.values())
        oldcfg=read(baseline/'config.json')
        for key in ['seed','dim','queries','slots','freeze_backbone','epochs','eval_every_epochs','lr','backbone_lr',
                    'warmup_epochs','final_lr_fraction','weight_decay','batch_size','amp','confidence','detection_thresholds_px']:
            assert cfg[key]==oldcfg[key]
        metrics_best=read(run/'evaluation_best/summary.json')
        assert abs(metrics_best['val']['detection']['4']['instance']['f1']-chosen['val_instance_f1_4px'])<1e-12
        loss_detection=read(run/f'validation_detection_epoch{loss_chosen["epoch"]:03d}.json')
        sources=[('old_loss',read(baseline/'evaluation_best/summary.json'),read(baseline/'status.json')['best_epoch']),
                 ('old_last',read(baseline/'evaluation_last/summary.json'),100),
                 ('aug_loss',{'val':loss_detection['summary']},loss_chosen['epoch']),
                 ('aug_f1',metrics_best,chosen['epoch']),
                 ('aug_last',read(run/'evaluation_last/summary.json'),100)]
        for version,result,epoch in sources:
            for split in ['train','val']:
                if split not in result:continue
                s=result[split]
                for t in ['2','4','8']:
                    for level in ['instance','fragment']:
                        rows.append({'model':english,'version':version,'epoch':epoch,'split':split,'tolerance_px':int(t),'level':level,
                                     **s['detection'][t][level],'empty_val_or_train_image_fp':s['empty_image_false_positive_instances'],
                                     'ungated_fragment_mean_px':s['ungated_matched_fragment_mean_px']})
        for ckpt in ['best','last']:
            per=read(run/f'evaluation_{ckpt}/val/per_image_metrics.json')
            for r in per:per_image.append({'model':english,'checkpoint':ckpt,'image_id':r['image_id'],**r['detection']['4']['instance'],
                                          'empty_pred_instances':r['empty_pred_instances'],'ungated_fragment_mean_px':r['ungated_mean_px']})
        old_per={r['image_id']:r for r in read(baseline/'evaluation_last/val/per_image_metrics.json')}
        changes=[]
        for r in read(run/'evaluation_best/val/per_image_metrics.json'):
            o=old_per[r['image_id']];a=r['detection']['4']['instance'];b=o['detection']['4']['instance']
            row={'model':english,'image_id':r['image_id'],'gt_instances':a['gt'],
                 'previous_last_pred_instances':b['pred'],'new_selected_pred_instances':a['pred'],
                 'previous_last_f1':b['f1'],'new_selected_f1':a['f1'],'delta_f1_pp':100*(a['f1']-b['f1'])}
            paired.append(row);changes.append(row)
        nonempty=[r for r in changes if r['gt_instances']>=3]
        for tag,case in [('best',max(nonempty,key=lambda r:r['delta_f1_pp'])),('worst',min(nonempty,key=lambda r:r['delta_f1_pp']))]:
            image_id=case['image_id']
            prior=Image.open(baseline/f'evaluation_last/val/overlays/{image_id}.png').convert('RGB')
            current=Image.open(run/f'evaluation_best/val/overlays/{image_id}.png').convert('RGB')
            width=prior.width//3;height=prior.height
            canvas=Image.new('RGB',(prior.width,height+28),'#171b23')
            panes=[prior.crop((0,0,width,height)),prior.crop((width,0,2*width,height)),current.crop((width,0,2*width,height))]
            for i,(pane,title) in enumerate(zip(panes,['Manual reference','Previous epoch 100',f'Augmented F1-selected epoch {chosen["epoch"]}'])):
                canvas.paste(pane,(width*i,28));ImageDraw.Draw(canvas).text((width*i+4,6),title,fill='white')
            canvas.save(root/f'{dirname}_change_{tag}.png')
        def value(version):return next(r['f1'] for r in rows if r['model']==english and r['version']==version and r['split']=='val' and r['level']=='instance' and r['tolerance_px']==4)
        audit['runs'][english]={'selected_epoch':chosen['epoch'],'loss_selected_epoch':loss_chosen['epoch'],
            'val_f1_4px':value('aug_f1'),'old_last_val_f1_4px':value('old_last'),
            'delta_selected_vs_old_last_pp':100*(value('aug_f1')-value('old_last')),
            'delta_last_vs_old_last_pp':100*(value('aug_last')-value('old_last')),
            'same_augmented_trajectory_selection_delta_pp':100*(value('aug_f1')-value('aug_loss')),
            'training_presentations':len(training),'updates':sum(r['optimizer_update'] for r in training),
            'skips':[{'epoch':r['epoch'],'step':r['step'],'image_id':r['image_id']} for r in training if not r['optimizer_update']],
            'flip_count':sum(r['augmentation']['horizontal_flip'] for r in training),
            'photometric_count':sum(r['augmentation']['photometric'] for r in training),
            'unchanged_core_from_previous_run':unchanged,'protected_labels_unchanged':True,
            'same_image_label_split_manifest_as_previous_run':True,
            'best_sha256':sha256(run/'best.pt'),'last_sha256':sha256(run/'last.pt')}
        state['status']='complete';state['evaluations']=['evaluation_best','evaluation_last'];dump(run/'status.json',state)
    assert {k:v for k,v in configs[0].items() if k not in ['representation','started_beijing']}=={k:v for k,v in configs[1].items() if k not in ['representation','started_beijing']}
    assert [(r['image_id'],r['augmentation']) for r in all_logs[0]]==[(r['image_id'],r['augmentation']) for r in all_logs[1]]
    audit['same_training_order_and_augmentation_draws_between_representations']=True
    audit['same_current_training_and_selection_source']={name:sha256(root/names[0][0]/'source'/name)==sha256(root/names[1][0]/'source'/name)
        for name in ['full_train.py','augmentation.py','selection.py','infer.py','detection_metrics.py']}
    assert all(audit['same_current_training_and_selection_source'].values())
    for name,data in [('comparison.csv',rows),('per_image_comparison_4px.csv',per_image),('paired_change_vs_previous_last.csv',paired)]:
        with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    dump(root/'experiment_audit.json',audit)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for _,english,_ in names:
        h=histories[english];v=[r for r in h if 'val_loss' in r]
        axes[0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h],label=english+' augmented train')
        axes[0].plot([r['epoch'] for r in v],[r['val_loss'] for r in v],'--',label=english+' clean val')
        axes[1].plot([r['epoch'] for r in v],[100*r['val_instance_f1_4px'] for r in v],marker='o',label=english)
        chosen=audit['runs'][english];axes[1].scatter([chosen['selected_epoch']],[100*chosen['val_f1_4px']],s=100,facecolors='none',edgecolors='black')
    axes[0].set(xlabel='Epoch',ylabel='Image-mean loss');axes[1].set(xlabel='Epoch',ylabel='Validation instance F1@4px (%)')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(root/'training_and_selection.png',dpi=170);plt.close(fig)
    versions=['old_loss','old_last','aug_loss','aug_f1','aug_last'];fig,ax=plt.subplots(figsize=(11,4.5));x=np.arange(5)
    for i,(_,english,_) in enumerate(names):
        y=[100*next(r['f1'] for r in rows if r['model']==english and r['version']==v and r['split']=='val' and r['level']=='instance' and r['tolerance_px']==4) for v in versions]
        bars=ax.bar(x+(i-.5)*.35,y,.35,label=english);ax.bar_label(bars,fmt='%.2f',fontsize=8)
    ax.set(xticks=x,xticklabels=['Previous\nloss-selected','Previous\nepoch 100','Augmented\nloss-selected','Augmented\nF1-selected','Augmented\nepoch 100'],ylabel='Validation instance F1@4px (%)',title='Same metric and confidence; single seed, development validation only')
    ax.legend();ax.margins(y=.2);fig.tight_layout();fig.savefig(root/'comparison_4px.png',dpi=170);plt.close(fig)
    lines=['# M3A：验证F1选模与数据增强对照','',
        '完成日期：2026-10-26（北京时间）。继续使用64张训练、22张开发验证；14张测试未参与。两种表示均完成100轮，结果保存到新目录，旧实验保留。','',
        '## 结论与比较边界','']
    for _,english,chinese in names:
        a=audit['runs'][english]
        lines.append(f"- {chinese}：新F1选模为第{a['selected_epoch']}轮，验证实例F1@4px={a['val_f1_4px']:.2%}；相对上一轮第100轮变化{a['delta_selected_vs_old_last_pp']:+.2f}个百分点。固定比较第100轮时，变化{a['delta_last_vs_old_last_pp']:+.2f}个百分点。")
    lines+=['',
        '本轮没有表现出一致的验证收益：Bézier仅小幅变化，折线较上一轮末轮退步；这不足以认为过拟合已经解决。增强后干净训练图的拟合指标也下降，因此训练/验证差距缩小不能直接解释为泛化改善，可能反映当前模型与预算下的优化难度增加。原因仍需单因素消融确认。',
        '',
        '这不是测试集成绩。选模与增强同时调整，不能把整体变化全部归因于增强；表中同时展示固定第100轮比较，以及新训练轨迹内F1选模/损失选模比较。未重跑“无增强+全程F1选模”的独立消融，也没有多种子统计证据。','',
        '## 验证集4px联合匹配结果','',
        '规则沿用上一轮：片段均距≤4px、P95≤8px、最大端点误差≤8px；完整物理实例要求有效片段数一致且全部一一匹配。置信度仍为0.5，不增加NMS或阈值搜索。','',
        '| 表示 | 实验/选模 | 轮次 | 实例TP/FP/FN | Precision | Recall | F1 | 两张空图误检实例 |',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for r in rows:
        if r['split']=='val' and r['level']=='instance' and r['tolerance_px']==4:
            lines.append(f"| {r['model']} | {r['version']} | {r['epoch']} | {r['tp']}/{r['fp']}/{r['fn']} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {r['empty_val_or_train_image_fp']} |")
    lines+=['','old_loss=上一轮最低val loss；old_last=上一轮末轮；aug_loss=本轮最低val loss；aug_f1=本轮F1选模；aug_last=本轮末轮。aug_loss指标直接来自该轮保存的逐图FP32验证预测，不需要重新训练。','',
        '## 新选模标准与增强','',
        '- 每5轮在未增强的22张验证图上进行FP32 RGB推理，按实例F1@4px最高选模；平局看F1@8px，再看更低验证总损失；完全平局保留较早轮。训练开始前写入preregistered_config.json。',
        '- 水平翻转概率0.5，翻转仅作用于原图有效区域，随后重新补边。所有控制点/折线点同步执行x→1−x，不裁剪控制点、不合并断段、不改实例ID。',
        '- 概率0.8施加轻微光度扰动：亮度/对比度各[0.85,1.15]，饱和度/gamma各[0.9,1.1]，均匀抽样。未启用裁剪、缩放、垂直翻转、模糊、噪声、擦除或遮挡，避免引入断线与不可见真值处理的新变量。',
        '- 增强仅在内存中生成；每图每轮参数由固定种子、epoch及排序索引确定。两种表示的6400个图像呈现顺序和增强参数逐项一致，原图/人工标签均未写回。',
        '- 网络、损失、骨干初始化、100轮、batch1、学习率与调度沿用上一轮；骨干参与微调、BN运行统计固定。每5轮保留候选权重，共20份，另有best.pt、best_loss.pt、last.pt，便于以后审计。','']
    for _,english,chinese in names:
        a=audit['runs'][english]
        lines.append(f"- {chinese}：有效更新{a['updates']}/6400次，AMP跳步{len(a['skips'])}次；翻转{a['flip_count']}次、光度增强{a['photometric_count']}次。最低损失权重为第{a['loss_selected_epoch']}轮，同轨迹改用F1选模的F1变化为{a['same_augmented_trajectory_selection_delta_pp']:+.2f}个百分点。")
    lines+=['','## 多容差与训练/验证差距','','| 表示 | 权重 | 集合 | 容差px | 实例F1 | 片段F1 |','|---|---|---|---:|---:|---:|']
    for r in rows:
        if r['version'] in ['aug_f1','aug_last'] and r['level']=='instance':
            f=next(x for x in rows if x['model']==r['model'] and x['version']==r['version'] and x['split']==r['split'] and x['tolerance_px']==r['tolerance_px'] and x['level']=='fragment')
            lines.append(f"| {r['model']} | {r['version']} | {r['split']} | {r['tolerance_px']} | {r['f1']:.2%} | {f['f1']:.2%} |")
    lines+=['','容差并不保证小于相邻线间距；空几何但存在性达标的query仍计实例FP。片段F1忽略父实例归属，因此不能代替物理实例F1。未设容差的匹配几何误差保存在JSON/CSV，排除了未匹配项，不能单独当作检测效果。','',
        '## 检查与限制','',
        '- augmentation_checks.json：64图、两种表示的翻转往返、曲线采样与仿射变换交换性、原数据不变、补边为零、验证增强拒绝、F1选模顺序与真实5片段AMP反向检查通过。',
        '- experiment_audit.json：两种表示配置/顺序/增强一致，模型/标签适配/损失/检测指标源码与上一轮一致；新best重载后的最终验证F1与选模记录一致；398个受保护文件哈希未变。',
        '- 若best与last的全部模型状态张量完全相同，evaluation_last复用已计算的evaluation_best预测，避免重复推理；对应identical_checkpoint_verification.json保存逐张量一致性检查和两份文件哈希。',
        '- 22张验证图已用于M2选择、基线分析和本轮选模，是反复使用的开发验证集；本轮任何改善都有验证集适应风险。需要后续预先固定方案、多种子和独立测试才能形成泛化结论。',
        '- 水平翻转与轻微光度增强适合作为本轮保守起点，但未证明最优。没有依据本轮结果反复调整增强范围或追加训练轮次。','',
        '## 图表与样例','',
        '![训练与F1选模](training_and_selection.png)','',
        '![与上一轮比较](comparison_4px.png)','',
        '![增强后的几何一致性示例](augmentation_preview_1364_20240519_173100_1_0_2_1.png)','',
        '![Bézier验证多线样例](bezier4_seed0/evaluation_best/val/overlays/1716_20240520_090101_1_0_2_1.png)','',
        '![折线验证多线样例](polyline16_seed0/evaluation_best/val/overlays/1716_20240520_090101_1_0_2_1.png)','',
        '以下按非空且至少3实例的验证图逐图F1变化，展示最大和最小差值样例；“最大差值”不保证一定为正。左为人工，中为上一轮末轮，右为本轮F1选模。全部逐图变化见paired_change_vs_previous_last.csv。','',
        '![Bézier最大差值样例](bezier4_seed0_change_best.png)','',
        '![Bézier最小差值样例](bezier4_seed0_change_worst.png)','',
        '![折线最大差值样例](polyline16_seed0_change_best.png)','',
        '![折线最小差值样例](polyline16_seed0_change_worst.png)','',
        '完整22张验证图在各模型evaluation_best/val/overlays和evaluation_last/val/overlays中，包含失败与空图。','',
        '## 文件与后续','',
        '结果根目录：`D:/DeepLearning/paper_work/experiments/m3a_augselect64_20261026/`。comparison.csv包含所有版本/集合/容差/层级；per_image_comparison_4px.csv提供逐图排查。配置为PowerLine-Curve-Detection/configs/augselect64.json，训练/评估命令见工程README。',
        '',
        '下一步依据固定协议分析定位误差、重复输出和空图误检，再决定是否改进高分辨率细线特征或做增强消融。保留当前结果，不将单轮变化宣称统计显著或完全解决过拟合；不提前进入自适应K/时序，也不要求重新标注整套数据。']
    (root/'M3A_增强与F1选模_对照报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

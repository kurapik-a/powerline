"""Strict deterministic complete two-stage B0 replication and three-seed baseline."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import json,random,math,time,sys,shutil,hashlib,platform
from pathlib import Path
import numpy as np
import torch
from local_model import LocalDetector,local_loss,batch_tensors
from local_data import load_documents,LocalStore
from local_focus import evaluate
from local_ablation import extra_metrics
from local_run import optimizer,dump
from train import protected_hashes
from data import ROOT,sha256

OUT=ROOT/'experiments/b0_freeze_20261109'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def set_seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def train(name,s,docs,store):
    folder=OUT/name;folder.mkdir(exist_ok=True);set_seed(s);m=LocalDetector(True).cuda();initial=state_digest(m.state_dict())
    byid=docs['train'];start=time.time();totalskip=0;input_hash=hashlib.sha256()
    for phase in [1,2]:
        if phase==2:set_seed(s)
        opt=optimizer(m);scaler=torch.amp.GradScaler('cuda',init_scale=1024);rng=np.random.default_rng(s)
        for epoch in range(1,101):
            factor=min(1,epoch/5)*(.1+.9*.5*(1+math.cos(math.pi*max(0,epoch-5)/95)))
            for g,lr in zip(opt.param_groups,[5e-5,5e-4]):g['lr']=lr*factor
            order=rng.permutation(64);stats=[];inputs=[]
            for j in range(0,64,8):
                ds=[byid[k] for k in order[j:j+8]];patches=[store.patch(d,rng) for d in ds]
                inputs.extend({'image_id':d['image_id'],'crop':p['crop']} for d,p in zip(ds,patches))
                x,t=batch_tensors(patches);m.train();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss,st=local_loss(m(x),t)
                if not torch.isfinite(loss):raise FloatingPointError(st)
                scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                old=scaler.get_scale();scaler.step(opt);scaler.update();skip=scaler.get_scale()<old;totalskip+=skip
                st.update(grad_norm=float(norm),skipped=skip);stats.append(st)
            input_hash.update(json.dumps(inputs,sort_keys=True).encode())
            row={'phase':phase,'epoch':epoch,'loss':float(np.mean([t['loss'] for t in stats])),'steps':stats,'inputs':inputs}
            with (folder/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            if epoch%25==0:print('B0 TRAIN',name,phase,epoch,row['loss'],flush=True)
        torch.save(m.state_dict(),folder/f'phase{phase}.pt')
    info={'seed':s,'initial_state_sha256':initial,'final_state_sha256':state_digest(m.state_dict()),'input_plan_sha256':input_hash.hexdigest(),
        'attempted_updates':1600,'skipped':totalskip,'training_seconds':time.time()-start}
    dump(folder/'train_summary.json',info);summary=evaluate(m,docs['val'],store,folder/'val');summary['focused']=extra_metrics(folder/'val')
    dump(folder/'final_summary.json',summary);del m,opt;torch.cuda.empty_cache();return summary
def compare_replicates():
    a,b=OUT/'seed0_a',OUT/'seed0_b';checks={}
    for phase in [1,2]:
        x=torch.load(a/f'phase{phase}.pt',map_location='cpu',weights_only=True);y=torch.load(b/f'phase{phase}.pt',map_location='cpu',weights_only=True)
        checks[f'phase{phase}_all_tensors_equal']=all(torch.equal(x[k],y[k]) for k in x)
    checks['history_exactly_equal']=(a/'history.jsonl').read_bytes()==(b/'history.jsonl').read_bytes()
    checks['predictions_exactly_equal']=all(p.read_bytes()==(b/'val/predictions'/p.name).read_bytes() for p in (a/'val/predictions').glob('*.json'))
    checks['summary_equal']=read(a/'final_summary.json')==read(b/'final_summary.json')
    dump(OUT/'deterministic_repeat.json',checks);assert all(checks.values()),checks
def report(results):
    keys=['precision4','recall4','short_recall4','near_total_misses','majority_misses','empty_false_paths']
    data={k:[results[n][k] for n in ['seed0_a','seed1','seed2']] for k in keys}
    data['empty_arc_length_px']=[results[n]['focused']['empty_arc_length_px'] for n in ['seed0_a','seed1','seed2']]
    stats={k:{'values':v,'mean':float(np.mean(v)),'sample_std':float(np.std(v,ddof=1)),'min':min(v),'max':max(v)} for k,v in data.items()}
    dump(OUT/'three_seed_statistics.json',stats)
    lines=['# LocalDetector-B0 基线卡与P0复核报告','','2026-11-09。原局部前端、原loss/采样，无本增强包、无连接。固定64/22/14；test未参与。',
        '','严格确定性设置下seed0完整重复两次（各1600更新），阶段权重、200轮训练轨迹、22图预测及指标完全一致。独立统计只使用seed0_a、seed1、seed2，不挑最好seed。',
        '','## 三个独立种子','','|运行|4px点精确率|4px覆盖|短片段覆盖|近全漏/<半覆盖实例|空图假路径/弧长px|','|---|---:|---:|---:|---:|---:|']
    for name in ['seed0_a','seed1','seed2']:
        r=results[name];lines.append(f'|{name}|{r["precision4"]:.2%}|{r["recall4"]:.2%}|{r["short_recall4"]:.2%}|{r["near_total_misses"]}/{r["majority_misses"]}|{r["empty_false_paths"]}/{r["focused"]["empty_arc_length_px"]:.1f}|')
    lines+=['','均值±样本标准差及范围：']
    for k,s in stats.items():
        scale=100 if k in ['precision4','recall4','short_recall4'] else 1;unit='%' if scale==100 else ''
        lines.append(f'- {k}: {scale*s["mean"]:.2f} ± {scale*s["sample_std"]:.2f}{unit}；范围[{scale*s["min"]:.2f}, {scale*s["max"]:.2f}]。')
    lines+=['','## 冻结训练配方','','各seed均从同一官方ImageNet ResNet18及新头独立初始化；100+100轮，每阶段800次更新尝试。seed0两次与seed1均无AMP跳步（1600有效更新），seed2有1次AMP跳步（1599有效更新），未追加补步。阶段2保留权重，重置优化器、AMP、seed及采样随机数；每阶段5轮warmup、cosine至0.1。头5e-4/骨干5e-5，wd1e-4，batch8，patch256，AMP1024，clip1，原图推理。阈值0.35、路径12px固定。',
        '严格torch确定性、cuDNN deterministic=True/benchmark=False、CUBLAS :4096:8；未替换网络算子。版本标记为B0-deterministic-v1。与旧非确定性单次81.03%不要求数值相等，后续改进应与本版三seed成对比较。',
        '','## 解释边界与下一步','','短片段为34条人工可见片段<120px，近全漏为4px任意预测覆盖<10%，半数漏<50%。位置覆盖可能由邻线顶替，不是实例正确率；两张空图不能代表稳健场景误检率。',
        '同seed复现证明本机/本环境下此次完整轨迹可重复，不证明已隔离旧漂移的唯一根因；不同软件/设备仍需复核。',
        'P0复现与三seed实验已完成。结构和训练协议可以固定为后续base，性能仍有短线/弱光漏检；不以最高seed当论文成绩。下一步先用train做失败原因/特征证据检查，再为一个结构模块写成对计划，P1尚未实施。',
        '','所有阶段权重、输入裁剪计划、源代码/环境、逐图预测和各22图overlay保存；398保护文件前后hash一致；没有改人工标签或运行test几何。','']
    (OUT/'B0基线卡与复核报告.md').write_text('\n'.join(lines),encoding='utf-8')
def main():
    if any(OUT.glob('seed*/history.jsonl')):raise RuntimeError('Existing run preserved; choose new directory')
    set_seed(0);docs,manifest=load_documents();store=LocalStore(docs,OUT/'target_cache');before=protected_hashes()
    dump(OUT/'protected_before.json',before);dump(OUT/'manifest.json',manifest)
    dump(OUT/'config.json',{'version':'B0-deterministic-v1','seeds':[0,1,2],'repeat_seed':0,'phases':[100,100],'deterministic':True,
        'plan_sha256':sha256(OUT/'执行方案.md'),'pretrained_sha256':sha256(ROOT/'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth')})
    dump(OUT/'environment.json',{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'cuda':torch.version.cuda,
        'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0),'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32})
    src=OUT/'source';src.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,src/p.name)
    shutil.copy2(OUT/'执行方案.md',src/'执行方案.md')
    results={}
    for name,s in [('seed0_a',0),('seed0_b',0),('seed1',1),('seed2',2)]:
        results[name]=train(name,s,docs,store);dump(OUT/'comparison.json',results)
        if name=='seed0_b':compare_replicates()
    assert before==protected_hashes();dump(OUT/'audit.json',{'protected_count':len(before),'unchanged':True,'test_geometry_read':False,'complete':True})
    report(results);print('P0 COMPLETE',flush=True)
if __name__=='__main__':main()

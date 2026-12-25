"""Paired factorial detector-only ablation with replayed training inputs."""
import json,math,time,shutil,hashlib,sys,itertools
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from local_focus import BASE,make_model,crop_at,evaluate,load_documents,LocalStore
from local_model import local_loss,batch_tensors
from local_run import seed,optimizer,dump
from local_graph import length
from train import protected_hashes
from data import ROOT,sha256

OUT=ROOT/'experiments/local_ablation_20261108'
PRIOR=ROOT/'experiments/local_focus_20261108'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def plans():
    c=[json.loads(s) for s in (PRIOR/'control/history.jsonl').read_text(encoding='utf-8').splitlines()]
    h=[json.loads(s) for s in (PRIOR/'hard_training/history.jsonl').read_text(encoding='utf-8').splitlines()]
    result=[]
    for cc,hh in zip(c,h):
        hd={x['image_id']:x for x in hh['inputs']};assert cc['epoch']==hh['epoch']
        result.append([{'image_id':x['image_id'],'crop0':x['crop'],'crop1':hd[x['image_id']]['crop'],'augmentation':hd[x['image_id']]['augment']} for x in cc['inputs']])
    assert len(result)==100 and all(len(x)==64 for x in result)
    return result

def patch(doc,store,spec,sampling,augmentation):
    assert doc['split']=='train';x,y,w,h=spec['crop1' if sampling else 'crop0'];p=crop_at(store.get(doc),x,y)
    a=spec['augmentation'] if augmentation else None
    if a:
        rgb=p['rgb'].astype(np.float32)/255
        rgb=((rgb-.5)*a['contrast']+.5).clip(0,1)**a['gamma']*a['gain']
        rgb+=np.random.default_rng(a['noise_seed']).normal(0,a['sigma'],rgb.shape).astype(np.float32)
        p['rgb']=(rgb.clip(0,1)*255).round().astype(np.uint8);p['rgb'][h:]=0;p['rgb'][:,w:]=0
    return p

def loss_fn(output,t,background,positive):
    loss,stats=local_loss(output,t)
    if not background and not positive:return loss,stats
    logits=output['heat'].float()[:,0];hard=logits.sum()*0;pos=hard
    for bi in range(len(logits)):
        valid=t['valid'][bi].bool()
        if background:
            values=F.softplus(logits[bi][(t['heat'][bi]<.01)&valid])
            hard=hard+(values.topk(min(1024,len(values))).values.mean() if len(values) else logits.sum()*0)
        if positive:
            means=[]
            for label in t['ids'][bi][valid].unique():
                if label<=0:continue
                mask=(t['ids'][bi]==label)&valid
                means.append(F.binary_cross_entropy_with_logits(logits[bi][mask],t['heat'][bi][mask].float()))
            if means:pos=pos+torch.stack(means).mean()
    hard=hard/len(logits);pos=pos/len(logits);loss=loss+.2*hard+.15*pos
    stats.update(loss=float(loss.detach()),hard_background=float(hard.detach()),balanced_positive=float(pos.detach()))
    return loss,stats

def extra_metrics(folder):
    rows=read(folder/'rows.json');empty=[];short=[]
    for row in rows:
        short.extend(f for f in row['fragments'] if f['length_px']<120)
        if row['gt_points']==0:
            pp=read(folder/'predictions'/f"{row['image_id']}.json")
            empty.append({'image_id':row['image_id'],'paths':len(pp),'sample_points':row['pred_points'],
                          'arc_length_px':sum(length(np.asarray(p)) for p in pp)})
    result={'empty_images':empty,'empty_arc_length_px':sum(x['arc_length_px'] for x in empty),
        'short_fragments':len(short),'short_near_total_misses':sum(f['covered4']/f['points']<.1 for f in short),
        'short_majority_misses':sum(f['covered4']/f['points']<.5 for f in short)}
    dump(folder/'focused_metrics.json',result);return result

def train_arm(name,s,a,bg,pos,docs,store,inputs):
    folder=OUT/name
    if (folder/'history.jsonl').exists():raise RuntimeError('Existing run preserved: '+name)
    folder.mkdir(exist_ok=True);seed();model=make_model('control');opt=optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    seed();byid={d['image_id']:d for d in docs['train']};start=time.time();skips=0;ph=hashlib.sha256();rh=hashlib.sha256()
    for epoch,ep in enumerate(inputs,1):
        factor=min(1,epoch/5)*(.1+.9*.5*(1+math.cos(math.pi*max(0,epoch-5)/95)))
        for group,lr in zip(opt.param_groups,[5e-5,5e-4]):group['lr']=lr*factor
        stats=[]
        for j in range(0,64,8):
            batch=[]
            for spec in ep[j:j+8]:
                p=patch(byid[spec['image_id']],store,spec,s,a);batch.append(p)
                rh.update(p['rgb'].tobytes());ph.update(json.dumps({'id':spec['image_id'],'crop':spec['crop1' if s else 'crop0'],'aug':spec['augmentation'] if a else None},sort_keys=True).encode())
            x,t=batch_tensors(batch);model.train();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss,st=loss_fn(model(x),t,bg,pos)
            if not torch.isfinite(loss):raise FloatingPointError(st)
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old=scaler.get_scale();scaler.step(opt);scaler.update();skip=scaler.get_scale()<old;skips+=skip
            st.update(grad_norm=float(norm),skipped=skip);stats.append(st)
        row={'epoch':epoch,'loss':float(np.mean([x['loss'] for x in stats])),'steps':stats,'seconds':time.time()-start}
        with (folder/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        if epoch%20==0:print('TRAIN',name,epoch,row['loss'],flush=True)
    torch.save(model.state_dict(),folder/'model.pt')
    info={'sampling':s,'augmentation':a,'background_loss':bg,'positive_loss':pos,'epochs':100,'attempted_updates':800,'skipped':skips,
        'seconds':time.time()-start,'input_plan_sha256':ph.hexdigest(),'rgb_stream_sha256':rh.hexdigest(),'model_sha256':sha256(folder/'model.pt')}
    dump(folder/'train_summary.json',info);summary=evaluate(model,docs['val'],store,folder/'val');summary['focused']=extra_metrics(folder/'val')
    del model,opt;torch.cuda.empty_cache();return summary

def checks(docs,store,inputs):
    byid={d['image_id']:d for d in docs['train']};spec=next(x for x in inputs[0] if x['augmentation'])
    d=byid[spec['image_id']];before=store.get(d)['rgb'].copy()
    p=patch(d,store,spec,1,0);q=patch(d,store,spec,1,1)
    assert all(np.array_equal(p[k],q[k]) for k in ['heat','direction','offset','ids','valid'])
    assert np.array_equal(before,store.get(d)['rgb'])
    seed();m=make_model('control');x,t=batch_tensors([q]);o=m(x)
    from local_focus import focus_loss
    seed();l1,_=focus_loss(o,t);seed();l2,_=loss_fn(o,t,1,1);assert torch.allclose(l1,l2,atol=1e-7)
    seed();l1,_=local_loss(o,t);seed();l2,_=loss_fn(o,t,0,0);assert torch.equal(l1,l2)
    for bg,pos in [(0,1),(1,0)]:
        l,_=loss_fn(o,t,bg,pos);assert torch.isfinite(l)
    dump(OUT/'checks.json',{'labels_unchanged_by_augmentation':True,'source_rgb_unchanged':True,'old_and_split_losses_equivalent':True,
        'train_ids_only':all(x['image_id'] in byid for ep in inputs for x in ep)})
    del m;torch.cuda.empty_cache()

def main():
    if OUT.exists() and any(OUT.glob('S*/history.jsonl')):
        raise RuntimeError('Existing experiment preserved; choose a new output directory. No resume support.')
    OUT.mkdir(exist_ok=True);seed();docs,manifest=load_documents();store=LocalStore(docs,OUT/'target_cache');inputs=plans()
    before=protected_hashes();dump(OUT/'protected_before.json',before);dump(OUT/'manifest.json',manifest);dump(OUT/'input_plans.json',inputs)
    config={'design':'2x2x2 S/A/L; conditional loss split','initial':str(BASE),'initial_sha256':sha256(BASE),'seed':0,'epochs':100,'updates_per_arm':800,
            'plan_sha256':sha256(OUT/'实验计划.md'),'selection':'fixed final epoch','relation':False,'threshold':.35,'min_path':12}
    dump(OUT/'config.json',config);src=OUT/'source';src.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,src/p.name)
    shutil.copy2(OUT/'实验计划.md',src/'plan_before_training.md')
    dump(OUT/'environment.json',{'python':sys.version,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)})
    checks(docs,store,inputs);results={}
    for s,a,l in itertools.product([0,1],repeat=3):
        name=f'S{s}A{a}L{l}';results[name]=train_arm(name,s,a,l,l,docs,store,inputs);dump(OUT/'comparison.json',results)
    differences=[results[f'S{s}A{a}L1']['empty_false_points']-results[f'S{s}A{a}L0']['empty_false_points'] for s,a in itertools.product([0,1],repeat=2)]
    trigger=sum(d>0 for d in differences)>=3 or results['S1A1L1']['empty_false_points']>=1.2*results['S1A1L0']['empty_false_points']
    dump(OUT/'conditional_decision.json',{'loss_paired_empty_point_differences':differences,'triggered':trigger})
    if trigger:
        for name,bg,pos in [('S1A1_bg_only',1,0),('S1A1_pos_only',0,1)]:
            results[name]=train_arm(name,1,1,bg,pos,docs,store,inputs);dump(OUT/'comparison.json',results)
    for s,a in itertools.product([0,1],repeat=2):
        x=read(OUT/f'S{s}A{a}L0/train_summary.json');y=read(OUT/f'S{s}A{a}L1/train_summary.json')
        assert x['rgb_stream_sha256']==y['rgb_stream_sha256'] and x['input_plan_sha256']==y['input_plan_sha256']
    assert protected_hashes()==before
    dump(OUT/'audit.json',{'protected_count':len(before),'protected_unchanged':True,'test_geometry_read':False,'paired_inputs_identical':True,
        'runs':len(results),'completed':True})
    print('FACTORIAL COMPLETE',len(results),flush=True)
if __name__=='__main__':main()

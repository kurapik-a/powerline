"""Detector-only diagnostics and fixed-budget ablations. Never learns from val labels."""
import json,math,time,sys,shutil
import copy,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import map_coordinates,maximum_filter
from scipy.spatial import cKDTree
from PIL import Image
from local_data import load_documents,LocalStore,sample_line
from local_model import LocalDetector,batch_tensors,local_loss,predict_maps,conv
from local_graph import trace_maps,length
from local_run import seed,optimizer,dump,overlay
from train import protected_hashes
from data import ROOT,sha256

OUT=ROOT/'experiments/local_focus_20261108'
BASE=ROOT/'experiments/local_relation_20261107/epoch_100/model.pt'

def cloud(paths):
    pp=[sample_line(p,1)[0] for p in paths]
    return np.concatenate(pp) if pp else np.empty((0,2))

def inspect_image(doc,maps,paths):
    p=cloud(paths);gt=[np.asarray(f['polyline_xy']) for ins in doc['instances'] for f in ins['fragments']];g=cloud(gt)
    pt=cKDTree(p) if len(p) else None;gtree=cKDTree(g) if len(g) else None
    rows=[]
    for ii,ins in enumerate(doc['instances']):
        for fi,frag in enumerate(ins['fragments']):
            q=sample_line(frag['polyline_xy'],1)[0];dist=pt.query(q)[0] if pt else np.full(len(q),np.inf)
            response=map_coordinates(maps['heat'][0],[q[:,1],q[:,0]],order=1,mode='nearest')
            near=map_coordinates(maximum_filter(maps['heat'][0],size=9),[q[:,1],q[:,0]],order=1,mode='nearest')
            rows.append({'instance':ii,'fragment':fi,'length_px':length(q),'points':len(q),'covered2':int((dist<=2).sum()),
                'covered4':int((dist<=4).sum()),'heat_mean':float(response.mean()),'heat_above035':float((response>=.35).mean()),
                'near_heat_above035':float((near>=.35).mean())})
    pred_dist=gtree.query(p)[0] if len(p) and gtree else np.full(len(p),np.inf)
    perinst=[]
    for ii in range(len(doc['instances'])):
        rr=[r for r in rows if r['instance']==ii];perinst.append(sum(r['covered4'] for r in rr)/sum(r['points'] for r in rr))
    return {'image_id':doc['image_id'],'pred_points':len(p),'gt_points':len(g),'pred_correct2':int((pred_dist<=2).sum()),
        'pred_correct4':int((pred_dist<=4).sum()),'gt_covered2':sum(r['covered2'] for r in rows),
        'gt_covered4':sum(r['covered4'] for r in rows),'paths':len(paths),'instance_coverage4':perinst,'fragments':rows}

def summarize(rows):
    keys=['pred_points','gt_points','pred_correct2','pred_correct4','gt_covered2','gt_covered4','paths']
    s={k:sum(r[k] for r in rows) for k in keys}
    for t in [2,4]:
        p=s[f'pred_correct{t}']/max(1,s['pred_points']);r=s[f'gt_covered{t}']/max(1,s['gt_points'])
        s[f'precision{t}']=p;s[f'recall{t}']=r;s[f'f1_{t}']=2*p*r/max(1e-12,p+r)
    ins=[x for r in rows for x in r['instance_coverage4']];short=[f for r in rows for f in r['fragments'] if f['length_px']<120]
    s.update(images=len(rows),instances=len(ins),near_total_misses=sum(x<.1 for x in ins),majority_misses=sum(x<.5 for x in ins),
        short_fragments=len(short),short_points=sum(f['points'] for f in short),short_covered4=sum(f['covered4'] for f in short),
        empty_false_paths=sum(r['paths'] for r in rows if not r['gt_points']),empty_false_points=sum(r['pred_points'] for r in rows if not r['gt_points']))
    s['short_recall4']=s['short_covered4']/max(1,s['short_points']);return s

def evaluate(model,docs,store,folder,diagnostic=False):
    rows=[]
    for i,d in enumerate(docs):
        rgb=store.get(d)['rgb'];maps=predict_maps(model,rgb);paths,trace=trace_maps(maps)
        row=inspect_image(d,maps,paths);row['trace']=trace;row['mean_luminance']=float((rgb.astype(np.float32)/255@np.array([.299,.587,.114])).mean())
        if diagnostic:
            loose,lt=trace_maps(maps,min_length=0);raw=inspect_image(d,maps,loose)
            row['before_length_filter_covered4']=raw['gt_covered4'];row['before_length_filter_pred_points']=raw['pred_points']
        rows.append(row);dump(folder/'predictions'/f"{d['image_id']}.json",[p.tolist() for p in paths])
        overlay(d,[[p] for p in paths],folder/'overlays'/f"{d['image_id']}.png")
        print('LOCAL EVAL',folder.name,i+1,flush=True)
    s=summarize(rows);s['dark_mean_lt025']=summarize([r for r in rows if r['mean_luminance']<.25])
    dump(folder/'rows.json',rows);dump(folder/'summary.json',s);return s

def diagnose():
    seed();OUT.mkdir(exist_ok=True);docs,manifest=load_documents();store=LocalStore(docs,OUT/'target_cache')
    dump(OUT/'manifest.json',manifest);dump(OUT/'protected_before.json',protected_hashes())
    model=LocalDetector(False).cuda();model.load_state_dict(torch.load(BASE,weights_only=True))
    evaluate(model,docs['val'],store,OUT/'baseline',diagnostic=True)
    # Training-only static hard-example locations, from the already trained RGB model.
    locations={}
    for i,d in enumerate(docs['train']):
        t=store.get(d);maps=predict_maps(model,t['rgb']);p=maps['heat'][0]
        fn=np.argwhere((t['ids']>0)&(p<.35)&(t['valid']>0))
        bg=(t['heat']<.01)&(t['valid']>0);candidate=np.flatnonzero(bg)
        if len(candidate):
            count=min(2048,len(candidate));v=p.ravel()[candidate];chosen=candidate[np.argpartition(v,-count)[-count:]]
            fp=np.stack(np.unravel_index(chosen,p.shape),axis=1)
        else:fp=np.empty((0,2),int)
        if len(fn)>4096:fn=fn[np.linspace(0,len(fn)-1,4096).astype(int)]
        locations[d['image_id']]={'fn_yx':fn.tolist(),'fp_yx':fp.tolist()}
        print('TRAIN MINING',i+1,len(fn),len(fp),flush=True)
    dump(OUT/'train_hard_locations.json',locations)
    print('DIAGNOSIS COMPLETE',flush=True)

class ContrastRaw(nn.Module):
    def __init__(self,old):
        super().__init__();self.stem=copy.deepcopy(old)
        # Preserve the exact original three-channel convolution algorithm at initialization.
        self.extra=nn.Conv2d(2,16,3,padding=1,bias=False);nn.init.zeros_(self.extra.weight)
        self.context=nn.ModuleList([nn.Conv2d(16,16,3,padding=d,dilation=d,groups=16) for d in [1,3,7]])
        self.project=nn.Conv2d(48,16,1);nn.init.zeros_(self.project.weight);nn.init.zeros_(self.project.bias)
    def forward(self,x):
        # Compute local variance in float32 even under mixed precision.
        with torch.autocast(device_type=x.device.type,enabled=False):
            rgb=x.float()*x.new_tensor([.229,.224,.225])[None,:,None,None]+x.new_tensor([.485,.456,.406])[None,:,None,None]
            gray=(rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
            norms=[]
            for k in [9,31]:
                mean=F.avg_pool2d(gray,k,1,k//2,count_include_pad=False)
                var=F.avg_pool2d(gray.square(),k,1,k//2,count_include_pad=False)-mean.square()
                norms.append(((gray-mean)/var.clamp_min(.0025).sqrt()).clamp(-5,5))
            features=torch.cat(norms,1)
        z=self.stem[2](self.stem[1](self.stem[0](x)+self.extra(features)))
        return z+self.project(torch.cat([F.silu(c(z)) for c in self.context],1))

def make_model(arm):
    m=LocalDetector(False);m.load_state_dict(torch.load(BASE,weights_only=True))
    if arm=='contrast_model':m.raw=ContrastRaw(m.raw)
    return m.cuda()

def focus_loss(output,t):
    loss,stats=local_loss(output,t);logits=output['heat'].float()[:,0];hard=logits.sum()*0;positive=hard
    for bi in range(len(logits)):
        valid=t['valid'][bi].bool();bg=(t['heat'][bi]<.01)&valid
        values=F.softplus(logits[bi][bg]);hard=hard+(values.topk(min(1024,len(values))).values.mean() if len(values) else logits.sum()*0)
        means=[]
        for label in t['ids'][bi][valid].unique():
            if label<=0:continue
            mask=(t['ids'][bi]==label)&valid
            means.append(F.binary_cross_entropy_with_logits(logits[bi][mask],t['heat'][bi][mask].float()))
        if means:positive=positive+torch.stack(means).mean()
    hard=hard/len(logits);positive=positive/len(logits);loss=loss+.2*hard+.15*positive
    stats.update(loss=float(loss.detach()),hard_background=float(hard.detach()),balanced_positive=float(positive.detach()))
    return loss,stats

def crop_at(t,x,y,size=256):
    out={}
    for key,value in t.items():
        if key=='rgb':
            canvas=np.zeros((size,size,3),np.uint8);s=value[y:y+size,x:x+size];canvas[:s.shape[0],:s.shape[1]]=s
        else:
            canvas=np.zeros((*value.shape[:-2],size,size),value.dtype);s=value[...,y:y+size,x:x+size];canvas[...,:s.shape[-2],:s.shape[-1]]=s
        out[key]=canvas
    return out

def focus_patch(doc,store,locations,rng):
    assert doc['split']=='train';t=store.get(doc);h,w=t['heat'].shape;mode=int(rng.integers(4));center=None
    if mode==0 and doc['instances']:
        fs=[f for ins in doc['instances'] for f in ins['fragments']];f=fs[int(rng.integers(len(fs)))];q,_=sample_line(f['polyline_xy'],1)
        center=q[int(rng.integers(len(q)))]
    elif mode in [1,2]:
        points=locations[doc['image_id']]['fn_yx' if mode==1 else 'fp_yx']
        if points:center=np.asarray(points[int(rng.integers(len(points)))])[::-1]
    if center is None:x=int(rng.integers(max(1,w-256+1)));y=int(rng.integers(max(1,h-256+1)))
    else:
        x=int(np.clip(center[0]-128+rng.integers(-64,65),0,max(0,w-256)))
        y=int(np.clip(center[1]-128+rng.integers(-64,65),0,max(0,h-256)))
    p=crop_at(t,x,y);spec={'mode':mode,'crop':[x,y,min(256,w-x),min(256,h-y)],'augment':None}
    if rng.random()<.4:
        gamma=float(rng.uniform(.6,1.6));contrast=float(rng.uniform(.6,1.2));gain=float(rng.uniform(.6,1.2));sigma=float(rng.uniform(0,.012));ns=int(rng.integers(2**31))
        a=p['rgb'].astype(np.float32)/255;a=((a-.5)*contrast+.5).clip(0,1)**gamma*gain
        a+=np.random.default_rng(ns).normal(0,sigma,a.shape).astype(np.float32);p['rgb']=(a.clip(0,1)*255).round().astype(np.uint8)
        # Preserve the original padding convention: no augmentation of nonexistent image pixels.
        ch,cw=spec['crop'][3],spec['crop'][2];p['rgb'][ch:]=0;p['rgb'][:,cw:]=0
        spec['augment']={'gamma':gamma,'contrast':contrast,'gain':gain,'sigma':sigma,'noise_seed':ns}
    return p,spec

def run_checks(docs,store,locations):
    seed();old=make_model('control');new=copy.deepcopy(old);new.raw=ContrastRaw(old.raw).cuda()
    d=docs['train'][0];original=store.get(d)['rgb'].copy();p,spec=focus_patch(d,store,locations,np.random.default_rng(3))
    x,t=batch_tensors([p]);old.eval();new.eval()
    with torch.no_grad():a=old(x);b=new(x)
    delta=max(float((a[k]-b[k]).abs().max()) for k in a);assert delta<1e-5,delta
    new.train();out=new(x);loss,_=focus_loss(out,t);loss.backward()
    extra=float(new.raw.extra.weight.grad.abs().sum());context=float(new.raw.project.weight.grad.abs().sum())
    assert torch.isfinite(loss) and extra>0 and context>0
    assert np.array_equal(original,store.get(d)['rgb'])
    empty=next(d for d in docs['train'] if not d['instances']);p,_=focus_patch(empty,store,locations,np.random.default_rng(4));x,t=batch_tensors([p])
    loss,_=focus_loss(new(x),t);assert torch.isfinite(loss)
    dump(OUT/'checks.json',{'initial_output_max_difference':delta,'new_contrast_grad_sum':extra,'new_context_grad_sum':context,
        'empty_loss_finite':True,'source_rgb_unchanged':True,'coordinates_unchanged':'photometric only; crop is shared by RGB and all target maps'})
    del old,new;torch.cuda.empty_cache()

def train_all():
    seed();docs,manifest=load_documents();store=LocalStore(docs,OUT/'target_cache');locations=json.loads((OUT/'train_hard_locations.json').read_text())
    assert protected_hashes()==json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'))
    if any((OUT/a/'history.jsonl').exists() for a in ['control','hard_training','contrast_model']):raise RuntimeError('Existing training runs preserved; use a new output directory')
    config={'arms':['control','hard_training','contrast_model'],'initial_checkpoint':str(BASE),'initial_sha256':sha256(BASE),
        'epochs':100,'batch':8,'patch':256,'seed':0,'selection':'fixed final epoch, no validation selection','threshold':.35,'min_path':12,
        'metrics':'unconnected paths','relation_training':False,'plan_sha256':sha256(OUT/'实验计划.md')}
    dump(OUT/'config.json',config);source=OUT/'source';source.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,source/p.name)
    dump(OUT/'environment.json',{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)})
    run_checks(docs,store,locations);summary={};plan_hashes={}
    for arm in config['arms']:
        folder=OUT/arm;folder.mkdir(exist_ok=True);seed();model=make_model(arm);opt=optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        # Identical sampling and embedding RNG for the two focused arms, regardless of added initialization draws.
        seed();rng=np.random.default_rng(0);start=time.time();skipped=0;ph=hashlib.sha256()
        for epoch in range(1,101):
            factor=min(1,epoch/5)*(.1+.9*.5*(1+math.cos(math.pi*max(0,epoch-5)/95)))
            for group,lr in zip(opt.param_groups,[5e-5,5e-4]):group['lr']=lr*factor
            order=rng.permutation(len(docs['train']));epochstats=[];specs=[]
            for j in range(0,len(order),8):
                patches=[]
                for k in order[j:j+8]:
                    d=docs['train'][k]
                    if arm=='control':p=store.patch(d,rng);spec={'crop':p['crop']}
                    else:p,spec=focus_patch(d,store,locations,rng)
                    spec['image_id']=d['image_id'];specs.append(spec);patches.append(p)
                x,t=batch_tensors(patches);model.train();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    loss,stats=(local_loss if arm=='control' else focus_loss)(model(x),t)
                if not torch.isfinite(loss):raise FloatingPointError(stats)
                scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                old=scaler.get_scale();scaler.step(opt);scaler.update();skip=scaler.get_scale()<old;skipped+=skip
                stats.update(grad_norm=float(norm),skipped=skip);epochstats.append(stats)
            ph.update(json.dumps(specs,sort_keys=True).encode())
            row={'epoch':epoch,'loss':float(np.mean([s['loss'] for s in epochstats])),'steps':epochstats,'inputs':specs,'seconds':time.time()-start}
            with (folder/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            if epoch%10==0:print('TRAIN',arm,epoch,row['loss'],flush=True)
        torch.save(model.state_dict(),folder/'model.pt');plan_hashes[arm]=ph.hexdigest()
        dump(folder/'train_summary.json',{'epochs':100,'attempted_updates':800,'skipped':skipped,'training_seconds':time.time()-start,
            'input_plan_sha256':ph.hexdigest(),'parameters':sum(p.numel() for p in model.parameters()),'model_sha256':sha256(folder/'model.pt')})
        summary[arm]=evaluate(model,docs['val'],store,folder/'val');dump(OUT/'comparison.json',summary)
        del model,opt;torch.cuda.empty_cache()
    assert plan_hashes['hard_training']==plan_hashes['contrast_model']
    unchanged=protected_hashes()==json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'));assert unchanged
    dump(OUT/'audit.json',{'protected_files_unchanged':unchanged,'protected_count':len(protected_hashes()),'focused_input_plans_identical':True,
        'input_plan_hashes':plan_hashes,'test_geometry_read':False,'all_runs_completed':True})
    print('ALL THREE RUNS COMPLETE',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='train':train_all()
    else:diagnose()

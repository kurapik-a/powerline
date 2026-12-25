"""Train-only weak Mask pretraining with an equal-update small-pool control."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,math,time,hashlib,shutil
from pathlib import Path
from collections import OrderedDict
import numpy as np,torch,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt,convolve
from skimage.morphology import skeletonize
from torch.nn import functional as F
from mask_pool_audit import OUT,VOC,read
from local_data import load_documents,LocalStore
from local_model import LocalDetector,batch_tensors,local_loss
from local_focus import evaluate,crop_at
from local_ablation import extra_metrics
from local_run import dump,optimizer
from b0_freeze import set_seed,state_digest
from train import protected_hashes
from data import ROOT,sha256

class WeakStore:
    def __init__(self):self.mem=OrderedDict();self.cache=OUT/'weak_targets';self.cache.mkdir(exist_ok=True)
    def get(self,row):
        i=row['image_id']
        if i in self.mem:self.mem.move_to_end(i);return self.mem[i]
        hp=self.cache/f'{i}_heat.npy';vp=self.cache/f'{i}_valid.npy'
        if not hp.exists():
            fg=np.array(Image.open(row['mask_path']))==1;sk=skeletonize(fg)
            heat=np.exp(-.5*(distance_transform_edt(~sk)/1.25)**2).astype(np.float16) if sk.any() else np.zeros(fg.shape,np.float16)
            deg=convolve(sk.astype(np.int16),np.ones((3,3),np.int16))-sk
            valid=1-cv2.dilate(((deg>2)&sk).astype(np.uint8),np.ones((3,3),np.uint8));np.save(hp,heat);np.save(vp,valid)
        t={'rgb':np.array(Image.open(row['image_path']).convert('RGB')),'heat':np.load(hp),'valid':np.load(vp)}
        self.mem[i]=t
        if len(self.mem)>32:self.mem.popitem(last=False)
        return t
    def patch(self,row,rng):
        t=self.get(row);h,w=t['heat'].shape;ys,xs=np.where(t['heat']>.8)
        if len(xs) and rng.random()<.75:
            k=int(rng.integers(len(xs)));x=int(np.clip(xs[k]-128+rng.integers(-64,65),0,max(0,w-256)));y=int(np.clip(ys[k]-128+rng.integers(-64,65),0,max(0,h-256)))
        else:x=int(rng.integers(max(1,w-256+1)));y=int(rng.integers(max(1,h-256+1)))
        p=crop_at(t,x,y);p['crop']=[x,y,min(256,w-x),min(256,h-y)];return p

def weak_loss(output,t,weights):
    logits=output['heat'].float();h=t['heat'].float()[:,None];v=t['valid'].float()[:,None];p=logits.sigmoid()
    bce=(F.binary_cross_entropy_with_logits(logits,h,reduction='none')*(1+15*h)*v).sum((1,2,3))/v.sum((1,2,3)).clamp_min(1)
    dice=1-(2*(p*h*v).sum((1,2,3))+1)/((p*v).sum((1,2,3))+(h*v).sum((1,2,3))+1)
    return ((bce+dice)*logits.new_tensor(weights)).mean()

def update(m,opt,scaler,patches,weak=False,weights=None):
    # Existing tensor adapter needs all target keys; weak-only targets use zero placeholders.
    if weak:
        for p in patches:
            p['direction']=np.zeros((2,256,256),np.float16);p['offset']=p['direction'].copy();p['ids']=np.zeros((256,256),np.int16)
    x,t=batch_tensors(patches);m.train();opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):
        o=m(x);loss=weak_loss(o,t,weights) if weak else local_loss(o,t)[0]
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
    scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    old=scaler.get_scale();scaler.step(opt);scaler.update()
    return {'loss':float(loss.detach()),'grad_norm':float(norm),'skipped':scaler.get_scale()<old}

def run(name,pool,docs,manual,weakstore,full_count,seed=0,root=OUT):
    dest=root/name;dest.mkdir(exist_ok=True);set_seed(seed);m=LocalDetector(True).cuda();initial=state_digest(m.state_dict())
    opt=optimizer(m);scaler=torch.amp.GradScaler('cuda',init_scale=1024);rng=np.random.default_rng(seed);counter=0;skips=0;start=time.time()
    for ep in range(1,6):
        factor=min(1,ep)*(.1+.9*.5*(1+math.cos(math.pi*(ep-1)/4)))
        for g,lr in zip(opt.param_groups,[5e-5,5e-4]):g['lr']=lr*factor
        if name=='full_mask':sequence=[pool[k] for k in rng.permutation(len(pool))]
        else:
            sequence=[]
            while len(sequence)<full_count:sequence.extend(pool[k] for k in rng.permutation(len(pool)))
            sequence=sequence[:full_count]
        specs=[];stats=[]
        for j in range(0,full_count,8):
            rr=sequence[j:j+8];pp=[weakstore.patch(r,rng) for r in rr];weights=[.5 if r['mask_conflict'] and not r.get('reviewed') else 1. for r in rr]
            st=update(m,opt,scaler,pp,True,weights);stats.append(st);skips+=st['skipped'];counter+=1
            specs.extend({'image_id':r['image_id'],'crop':p['crop'],'weight':w} for r,p,w in zip(rr,pp,weights))
            if counter%100==0:print('MASK PRETRAIN',name,ep,counter,st['loss'],flush=True)
        with (dest/'pretrain_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'epoch':ep,'updates':stats,'inputs':specs})+'\n')
    torch.save(m.state_dict(),dest/'pretrain.pt');pre_seconds=time.time()-start
    finehash=hashlib.sha256();fine_skips=0
    for phase in [1,2]:
        set_seed(seed);rng=np.random.default_rng(seed);opt=optimizer(m);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        for ep in range(1,101):
            factor=min(1,ep/5)*(.1+.9*.5*(1+math.cos(math.pi*max(0,ep-5)/95)))
            for g,lr in zip(opt.param_groups,[5e-5,5e-4]):g['lr']=lr*factor
            seq=[docs['train'][k] for k in rng.permutation(64)];stats=[];specs=[]
            for j in range(0,64,8):
                ds=seq[j:j+8];pp=[manual.patch(d,rng) for d in ds];st=update(m,opt,scaler,pp);stats.append(st);fine_skips+=st['skipped']
                specs.extend({'image_id':d['image_id'],'crop':p['crop']} for d,p in zip(ds,pp))
            finehash.update(json.dumps(specs,sort_keys=True).encode())
            with (dest/'fine_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'phase':phase,'epoch':ep,'steps':stats,'inputs':specs})+'\n')
            if ep%25==0:print('MANUAL FINE',name,phase,ep,np.mean([s['loss'] for s in stats]),flush=True)
        torch.save(m.state_dict(),dest/f'fine_phase{phase}.pt')
    info={'initial_state_sha256':initial,'pretrain_pool':len(pool),'pretrain_updates':counter,'pretrain_presentations':5*full_count,'pretrain_skips':skips,
        'fine_updates':1600,'fine_skips':fine_skips,'fine_plan_sha256':finehash.hexdigest(),'pretrain_seconds':pre_seconds,'total_training_seconds':time.time()-start,
        'final_state_sha256':state_digest(m.state_dict())}
    dump(dest/'train_summary.json',info);result=evaluate(m,docs['val'],manual,dest/'val');result['focused']=extra_metrics(dest/'val');dump(dest/'final_summary.json',result)
    del m,opt;torch.cuda.empty_cache();return result,info

def main():
    if any(OUT.glob('*/pretrain_history.jsonl')):raise RuntimeError('Existing training preserved; use new directory')
    set_seed(0);before=protected_hashes();assert before==read(OUT/'protected_before.json');rows=read(OUT/'audit_rows.json')
    docs,manifest=load_documents();assert set(d['image_id'] for d in docs['train'])<=set(r['image_id'] for r in rows)
    known_empty={d['image_id'] for d in docs['train'] if not d['instances']}
    pool=[r for r in rows if r['decode_valid'] and (not r['empty'] or r['image_id'] in known_empty)]
    small=[r for r in pool if r['image_id'] in {d['image_id'] for d in docs['train']}]
    assert len(pool)==1490 and len(small)==64;excluded=[r for r in rows if r not in pool]
    dump(OUT/'training_usage.json',{'pool_ids':[r['image_id'] for r in pool],'control_ids':[r['image_id'] for r in small],
        'deferred_empty_ids':[r['image_id'] for r in excluded],'all_training_split':'train','test_geometry_read':False})
    dump(OUT/'config.json',{'seed':0,'pretrain_epochs':5,'full_pool':len(pool),'updates_each':935,'fine_epochs':[100,100],
        'architecture':'unchanged LocalDetector','pretrain_targets':'auto_suggested mask skeleton heat only','conflict_weight':.5,'threshold':.35,'min_path':12,
        'plan_sha256':sha256(OUT/'实验方案.md')})
    src=OUT/'source';src.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,src/p.name)
    shutil.copy2(OUT/'实验方案.md',src/'实验方案.md')
    dump(OUT/'environment.json',{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'deterministic':True})
    manual=LocalStore(docs,OUT/'manual_targets');ws=WeakStore();results={};infos={}
    # Small pool first provides the equal-additional-updates control.
    for name,rr in [('small_mask_control',small),('full_mask',pool)]:
        results[name],infos[name]=run(name,rr,docs,manual,ws,len(pool));dump(OUT/'comparison.json',results)
    assert infos['full_mask']['initial_state_sha256']==infos['small_mask_control']['initial_state_sha256']
    assert infos['full_mask']['fine_plan_sha256']==infos['small_mask_control']['fine_plan_sha256']
    assert protected_hashes()==before
    unchanged=all(sha256(r['image_path'])==r['image_sha256'] and sha256(r['mask_path'])==r['mask_sha256'] for r in rows)
    assert unchanged;dump(OUT/'audit_final.json',{'manual_protected_unchanged':True,'protected_count':len(before),'all_1492_image_mask_hashes_unchanged':True,
        'training_only_original_train':True,'test_geometry_read':False,'same_initial_model':True,'shared_fine_input_plan':True,'complete':True})
    print('FULL MASK EXPERIMENT COMPLETE',flush=True)
if __name__=='__main__':main()

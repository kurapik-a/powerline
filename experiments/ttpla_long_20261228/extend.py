from pathlib import Path
import sys
L=Path(__file__).resolve().parent
old=L.parent/'ttpla_extra_20261227'
sys.path.insert(0,str(old))
from run import *
assert M==old
def plan():
    rng=np.random.default_rng(0)
    seq=[]
    for ep in range(12):
        for i in rng.permutation(905):
            r=tt['train'][i]
            a=np.load(C/(r['key']+'.npy'),mmap_mode='r')
            for _ in range(3 if rng.random()<.8 else 1):
                y,x=rng.integers([0,0],[103,481])
                if a[y:y+384,x:x+384,5].any():break
            seq.append([int(i),int(y),int(x),bool(rng.random()<.5),bool(rng.random()<.5)])
    return seq

def extend(arm):
    seed()
    d=L/arm; d.mkdir(exist_ok=True)
    assert not (d/'train.jsonl').exists()
    src=M/arm/'final.pt'
    assert sha(src)==read(M/arm/'train.json')['weight']
    if not (L/'plan.json').exists():
        all_seq=plan()
        assert all_seq[:1810]==read(M/'plan.json')
        write(L/'plan.json',all_seq[1810:])
    seq=read(L/'plan.json')
    assert len(seq)==9050
    model=make(arm)
    model.load_state_dict(torch.load(src,map_location='cpu',weights_only=True))
    model.cuda().train()
    encoder=model.segformer if arm=='seg' else model.backbone
    ids={id(p) for p in encoder.parameters()}
    sets=[[p for p in model.parameters() if p.requires_grad and (id(p) in ids)==q] for q in (True,False)]
    rates=(5e-5,5e-4) if arm=='seg' else (2e-5,2e-4)
    opt=torch.optim.AdamW([{'params':p} for p in sets],weight_decay=.01)
    jit=torch.Generator(device='cuda').manual_seed(0)
    t0=time.time()
    if arm=='yolact':
        import yolo
        loss_fn=yolo.loss_fn()

    for _ in range(724):torch.rand(5,device='cuda',generator=jit)
    config=dict(arm=arm,seed=0,init=sha(src),plan=sha(L/'plan.json'),rates=rates,
                source=sha(Path(__file__)),base=sha(M/'run.py'),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    write(d/'setup.json',config)
    saved={}
    with (d/'train.jsonl').open('x') as log:
        for step in range(1810):
            data,targets=zip(*(sample(t,arm!='seg') for t in seq[step*5:step*5+5]))
            u=torch.from_numpy(np.stack(data)).cuda().permute(0,3,1,2).float()
            def uniform(a,b):return torch.empty(5,1,1,1,device='cuda').uniform_(a,b,generator=jit)
            x=((u[:,:3]/255-.5)*uniform(.8,1.2)+.5+uniform(-.09,.09)).clamp(0,1)
            mult=min(1,(step+1)/20)*(.10+.90*(1+math.cos(math.pi*step/1810))/2)
            for g,r in zip(opt.param_groups,rates):g['lr']=r*mult
            opt.zero_grad(set_to_none=True)
            if arm=='mask':
                terms=model(list(x),list(targets))
            elif arm=='seg':
                with torch.autocast('cuda',dtype=torch.bfloat16):z=seglogits(model,x)
                z=z.float();p=z.sigmoid()
                sk=u[:,5:6];v=1-u[:,4:5]
                t=torch.maximum(torch.maximum(sk,.65*u[:,3:4]),.32*F.max_pool2d(sk,3,1,1))
                terms={'bce':(F.binary_cross_entropy_with_logits(z,t,reduction='none')*(1+3*t)*v).sum()/v.sum().clamp_min(1),
                       'dice':.35*(1-(2*(p*t*v).sum()+1)/(((p+t)*v).sum()+1))}
            else:terms=yolo.loss(model,x,targets,loss_fn)
            loss=sum(terms.values())
            assert torch.isfinite(loss),terms
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            row=dict(step=step+363,epoch=3+step//181,loss=float(loss.detach()),skip=False,secs=round(time.time()-t0,2),terms={k:float(z.detach()) for k,z in terms.items()})
            print(json.dumps(row),file=log,flush=True)

            if (step+1)%181==0:
                ep=row['epoch']
                if ep%2==0:
                    f=d/f'epoch{ep}.pt'
                    torch.save(model.state_dict(),f)
                    saved[str(ep)]=sha(f)
                    write(d/'saved.json',saved)
                print(arm,ep,row['loss'],row['secs'],flush=True)
    write(d/'train.json',dict(**config,saved=saved,steps=1810,skip=0))
if __name__=='__main__':extend(sys.argv[1])


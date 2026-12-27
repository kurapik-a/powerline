import sys,hashlib,json,time,math
from pathlib import Path
M=Path(__file__).resolve().parent
P=M.parent/'p0_transfer_20261226'
sys.path.insert(0,str(P))
from ttfit import model0,torch,np,C,read,write,V,old,Image,predict_maps,sha,F,set_seed,state_digest
from local_data import build_target
K=M/'cache'
A=V/'seed0/fine_final.pt'
B=P/'transfer.pt'
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def prepare():
    info=read(P/'ttfit.json')
    assert sha(A)==info['init'] and sha(B)==info['final'] and sha(P/'ttmanifest.json')==info['manifest']
    tr,va=old.load_confirmed_docs()
    tt=read(P/'ttmanifest.json')
    assert (len(tr),len(va))==(64,22)
    assert [len(tt[s]) for s in ('train','val','test')]==[905,109,220]
    ttkeys=[r['key'] for r in tt['train']]
    assert len(set(ttkeys))==905 and not set(ttkeys)&{r['key'] for s in ('val','test') for r in tt[s]}
    K.mkdir(exist_ok=True)
    init=model0()
    crops=[]
    for d in tr:
        rgb=np.array(Image.open(d['image_path']).convert('RGB'))
        out=K/(d['image_id']+'.npy')
        if not out.exists():
            teacher=predict_maps(init,rgb)['heat'][0]
            target=build_target(d)
            t=np.rint(255*(.75*teacher+.25*target['heat'].astype('float32'))).astype('uint8')
            np.save(out,np.dstack([rgb,t,1-target['valid'],(target['heat']>.6).astype('uint8')]))
        crops.append(out)
    data=dict(seed=0,base=info['init'],transfer=info['final'],manifest=info['manifest'],train64=digest(tr),val22=digest(va),
              manual={d['image_id']:sha(Path(d['image_path'])) for d in tr},cache={f.stem:sha(f) for f in crops},
              tt={k:sha(C/(k+'.npy')) for k in ttkeys},bundle=sha(P/'cache/v20/fit.pkl'))
    assert data['bundle']==read(P/'v20.json')['fit']
    if (M/'inputs.json').exists():assert data==read(M/'inputs.json')
    else:write(M/'inputs.json',data)
    return crops,[C/(k+'.npy') for k in ttkeys]
def train(name,manual,tt):
    assert name in ['C','D','E'] and not (M/f'{name}.pt').exists()
    model=model0()
    bb=list(model.backbone.parameters());ids={id(p) for p in bb}
    opt=torch.optim.AdamW([dict(params=bb,lr=2e-5),dict(params=[p for p in model.parameters() if id(p) not in ids],lr=2e-4)],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=2048)
    batch=5
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    model.train()
    # Separate streams for image IDs, geometry, and inversion so D/E have identical sampling.
    mi,ti,g,h,inv=[np.random.default_rng(s) for s in (10,11,12,13,14)]
    ms=iter(np.concatenate([mi.permutation(64) for _ in range(29)]))
    ts=iter(ti.permutation(905))
    plan=[];flips=[];t0=time.time()
    with (M/f'{name}.jsonl').open('x') as log:
        for step in range(362):
            n=5 if name=='C' else 2+step%2
            crops=[]
            for j in range(5):
                is_source=j<n
                rng=g if is_source else h
                p=manual[next(ms)] if is_source else tt[next(ts)]
                a=np.load(p,mmap_mode='r')
                if min(a.shape[:2])<384:
                    hh,ww=a.shape[:2]
                    dy,dx=max(0,384-hh),max(0,384-ww)
                    a=np.pad(a,((dy//2,dy-dy//2),(dx//2,dx-dx//2),(0,0)),mode='reflect')
                    outside=np.ones(a.shape[:2],bool)
                    outside[dy//2:dy//2+hh,dx//2:dx//2+ww]=False
                    a[outside,4]=1
                    a[outside,5]=0
                for _ in range(3 if rng.random()<.8 else 1):
                    y,x=rng.integers([0,0],[a.shape[0]-383,a.shape[1]-383])
                    b=a[y:y+384,x:x+384]
                    if b[:,:,5].any():break
                fx,fy=rng.random(2)<.5
                if fx:b=b[:,::-1]
                if fy:b=b[::-1]
                b=b.copy()
                neg=bool(inv.random()<.30 and name!='D')
                if neg:b[:,:,:3]=255-b[:,:,:3]
                flips.append(neg)
                plan.append([int(is_source),p.stem,int(y),int(x),int(fx),int(fy)])
                crops.append(b)
            u=torch.from_numpy(np.stack(crops)).cuda().permute(0,3,1,2).float()
            x=u[:,:3]/255
            x=((x-.5)*torch.empty(batch,1,1,1,device='cuda').uniform_(.8,1.2)+.5+torch.empty(batch,1,1,1,device='cuda').uniform_(-.09,.09)).clamp(0,1)
            gt,valid,sk=u[:,3:4],1-u[:,4:5],u[:,5:6]
            t=torch.maximum(sk,.65*gt)
            t=torch.maximum(t,.32*F.max_pool2d(sk,3,1,1))
            t[:n]=gt[:n]/255
            mult=min(1,(step+1)/20)*(.15+.85*(1+math.cos(math.pi*step/362))/2)
            for pg,base in zip(opt.param_groups,[2e-5,2e-4]):pg['lr']=mult*base
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z=model((x-mu)/sd)['heat'].float()
            pred=z.sigmoid()
            loss_b=(F.binary_cross_entropy_with_logits(z,t,reduction='none')*valid*(1+3*t)).sum()/valid.sum().clamp_min(1)
            dice=1-(2*(pred*t*valid).sum()+1)/(((pred+t)*valid).sum()+1)
            loss=loss_b+.35*dice
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            prev=scaler.get_scale()
            scaler.step(opt);scaler.update()
            print(json.dumps(dict(step=step+1,n=n,loss=loss.item(),skip=scaler.get_scale()<prev,norm=float(norm))),file=log,flush=True)
            if (step+1)%100==0:print(name,step+1,flush=True)
    write(M/f'{name}_plan.json',dict(crops=plan,neg=flips))
    dest=M/f'{name}.pt'
    torch.save(model.state_dict(),dest)
    write(M/f'{name}.json',dict(name=name,seed=0,steps=362,source=sum(p[0] for p in plan),inv=sum(flips),plan=digest(plan),state=state_digest(model.state_dict()),weight=sha(dest),seconds=time.time()-t0))
    print(name,'done',flush=True)
if __name__=='__main__':
    manual,tt=prepare()
    for arm in sys.argv[1:]:train(arm,manual,tt)

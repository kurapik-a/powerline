from inputs import *
from ttdata import C,cv2,index
from torch.nn import functional as F
import math
def model0():
    set_seed(0)
    p=V/'seed0/fine_final.pt'
    model=build_model_3s('L4_thinline_hrnet',pretrained=False)
    model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    assert state_digest(model.state_dict())==read(p.parent/'train_summary.json')['final_state_sha256']
    return model.cuda()
def train():
    assert not (O/'transfer.pt').exists() and not (O/'ttfit.jsonl').exists()
    assert (O/'ttmanifest.json').exists()
    model=model0()
    bb=list(model.backbone.parameters());keys={id(p) for p in bb}
    opt=torch.optim.AdamW([dict(params=bb,lr=2e-5),dict(params=[p for p in model.parameters() if id(p) not in keys],lr=2e-4)],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=2048)
    rs=index()['train'];rng=np.random.default_rng(0)
    batch=5;epochs=2;step=0;total=epochs*(len(rs)//batch)
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    model.train()
    # One random crop per training photo per epoch. Keep a subset of true background crops.
    for epoch in range(epochs):
        ids=rng.permutation(len(rs))
        for start in range(0,len(rs),batch):
            crops=[]
            for i in ids[start:start+batch]:
                a=np.load(C/(rs[i]['key']+'.npy'),mmap_mode='r')
                for _ in range(3 if rng.random()<.8 else 1):
                    y,x=rng.integers([0,0],[103,481])
                    b=a[y:y+384,x:x+384]
                    if b[:,:,5].any():break
                if rng.random()<.5:b=b[:,::-1]
                if rng.random()<.5:b=b[::-1]
                crops.append(b.copy())
            u=torch.from_numpy(np.stack(crops)).cuda().permute(0,3,1,2).float()
            x=u[:,:3]/255
            x=((x-.5)*torch.empty(batch,1,1,1,device='cuda').uniform_(.8,1.2)+.5+torch.empty(batch,1,1,1,device='cuda').uniform_(-.09,.09)).clamp(0,1)
            gt,valid,sk=u[:,3:4],1-u[:,4:5],u[:,5:6]
            t=torch.maximum(sk,.65*gt)
            t=torch.maximum(t,.32*F.max_pool2d(sk,3,1,1))
            mult=min(1,(step+1)/20)*(.15+.85*(1+math.cos(math.pi*step/total))/2)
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
            step+=1
            with (O/'ttfit.jsonl').open('a') as f:print(json.dumps(dict(step=step,epoch=epoch,loss=loss.item(),skip=scaler.get_scale()<prev,norm=float(norm))),file=f)
            if step%50==0:print(step,loss.item(),flush=True)
    torch.save(model.state_dict(),O/'transfer.pt')
    write(O/'ttfit.json',dict(seed=0,epochs=epochs,steps=step,init=sha(V/'seed0/fine_final.pt'),final=sha(O/'transfer.pt'),manifest=sha(O/'ttmanifest.json'),peak_MB=torch.cuda.max_memory_allocated()/1e6))
if __name__=='__main__':train()

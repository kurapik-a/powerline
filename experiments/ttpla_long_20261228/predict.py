"""Inference shared by validation and the locked evaluation."""
from extend import *
import grid as g

def net(arm,ep):
    seed()
    f=g.path(arm,ep)
    expected=read(M/arm/'train.json')['weight'] if ep==2 else read(L/arm/'train.json')['saved'][str(ep)]
    assert sha(f)==expected
    model=make(arm)
    model.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    if arm=='mask':model.transform.min_size=(486,)
    return model.cuda().eval()

@torch.inference_mode()
def forward(arm,model,rgb,scores):
    x=torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(2,0,1)[None].float()/255
    if arm=='seg':
        prob=seglogits(model,F.pad(x,(0,0,0,26),mode='reflect'))[0,0,:486].float().sigmoid().cpu().numpy()
        assert np.isfinite(prob).all()
        return {0.:prob},None
    if arm=='mask':
        det=model(list(x))[0]
        out=det['boxes'],det['scores'],det['masks'][:,0]
    else:
        import yolo
        out=yolo.infer(model,x)
    blank=np.zeros((486,864),np.float32)
    if out is None:return {s:blank for s in scores},None
    box,sc,ms=out
    assert all(torch.isfinite(v).all() for v in out)
    probs={}
    for s in sorted(set(scores)):
        b=sc>=s
        probs[s]=ms[b].amax(0).cpu().numpy() if b.any() else blank
    return probs,out

def cache_validation(arm,ep):
    sub=g.tag(arm,ep);sub.mkdir(parents=True,exist_ok=True)
    if (sub/'ready.json').exists():
        assert g.read(sub/'ready.json')['weight']==sha(g.path(arm,ep))
        return
    t=time.time()
    model=net(arm,ep)
    keys=[]
    for r in tt['val']:
        k=r['key'];keys.append(k)
        rgb=np.load(C/(k+'.npy'))[:,:,:3]
        pp,_=forward(arm,model,rgb,g.scores(arm))
        np.save(sub/(k+'.npy'),np.stack([np.packbits(pp[s]>=m) for s,m in g.points(arm)]))
    assert len(set(keys))==109
    g.dump(sub/'ready.json',dict(keys=keys,weight=sha(g.path(arm,ep)),source=sha(Path(__file__)),grid=g.points(arm)))
    print('cached',arm,ep,round(time.time()-t,1),flush=True)

if __name__=='__main__':
    assert all((L/a/'train.json').exists() for a in g.ARMS)
    for a in g.ARMS:
        for ep in g.EPOCHS:cache_validation(a,ep)


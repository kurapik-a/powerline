"""Validation-only sensitivity. Never changes main test thresholds."""
from evaluate import *
@torch.inference_mode()
def probe(arm):
    seed()
    d=M/arm
    net=make(arm)
    net.load_state_dict(torch.load(d/'final.pt',map_location='cpu',weights_only=True))
    if arm=='mask':net.transform.min_size=(486,)
    else:import yolo
    net.cuda().eval()
    settings=[(.5,.35),(.25,.35),(.05,.35),(.05,.20)]
    rows={k:[] for k in settings}
    for r in tt['val']:
        a=np.load(C/(r['key']+'.npy'));sk=a[:,:,5]
        x=torch.from_numpy(a[:,:,:3].copy()).cuda().permute(2,0,1)[None].float()/255
        if arm=='mask':
            dr=net(list(x))[0];sc,ms=dr['scores'],dr['masks'][:,0]
        else:
            out=yolo.infer(net,x)
            if out is None:sc=torch.zeros(0,device='cuda');ms=None
            else:_,sc,ms=out
        for st,mt in settings:
            b=sc>=st
            prob=ms[b].amax(0).cpu().numpy() if b.any() else np.zeros(sk.shape,np.float32)
            paths=q.trace_prob_skeleton(prob,mt,12.)
            rows[st,mt].append(q._score_one(paths,a[:,:,3],sk,np.zeros_like(sk),1.))
    stats=[]
    for (st,mt),rr in rows.items():
        res=q._agg_run(rr,arm,arm,0,'864')
        if st==.5:assert res['skel_f1_4']==read(d/'val.json')['skel_f1_4']
        rec=dict(arm=arm,score=st,mask=mt,precision=res['skel_p4'],recall=res['skel_r4'],f1=res['skel_f1_4'],no_paths=sum(not z['n_paths'] for z in rr if z['has_cable']),empty_arc=res['empty_fp_arc_864'])
        print(rec,flush=True);stats.append(rec)
    write(d/'val_sensitivity.json',stats)
if __name__=='__main__':
    for arm in ('mask','yolact'):probe(arm)


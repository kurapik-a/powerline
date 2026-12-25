from b0_freeze import set_seed,state_digest,read
from local_focus import cloud
from local_model import LocalDetector,predict_maps
from local_data import load_documents,sample_line
from local_graph import trace_maps,length
from data import ROOT,sha256
from scipy.spatial import cKDTree
from PIL import Image
import torch,numpy as np,csv
base=ROOT/'experiments/fullmask_reviewed_v1'
out=ROOT/'experiments/b0full_diagnosis_v1'
out.mkdir(exist_ok=True)
docs,_=load_documents()
for name in ['local_graph.py','local_model.py','local_data.py','local_focus.py']:
    assert sha256(ROOT/'PowerLine-Curve-Detection'/name)==sha256(base/'source'/name)
def run(d,train):
    rgb=np.array(Image.open(d['image_path']).convert('RGB'))
    h,w=rgb.shape[:2]
    frags=[(i,j,*sample_line(f['polyline_xy'],1)) for i,a in enumerate(d['instances']) for j,f in enumerate(a['fragments'])]
    q=np.concatenate([x[2] for x in frags])
    t=np.concatenate([x[3] for x in frags])
    n=t[:,::-1]*[-1,1]
    pos=np.stack([q,q+8*n,q-8*n],axis=0).round().astype(int)
    x,y=pos.transpose(2,0,1)
    valid=(x>=0)&(y>=0)&(x<w)&(y<h)&(cKDTree(q).query(pos)[0]>=6)
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    maps=predict_maps(model,rgb)
    feats={}
    for k,v in cache.items():
        scale=2 if k=='early' else 1
        if k=='early':
            # stride 2, sample bilinearly on the original pixel grid
            xx=x/2;yy=y/2
            grid=torch.tensor(np.stack([2*xx/(v.shape[3]-1)-1,2*yy/(v.shape[2]-1)-1],-1),device='cuda',dtype=torch.float32)
            a=torch.nn.functional.grid_sample(v,grid[None],align_corners=True,padding_mode='border')[0]
        else:a=v[0,:,y,x]
        feats[k]=a.permute(1,2,0).cpu().numpy()
    cache.clear()
    if train:
        for k,a in feats.items():
            diff=(a[0]-a[1:])[valid[1:]][::4].astype(float)
            gram[k]+=diff.T@diff
            rhs[k]+=diff.sum(0)
        return
    heat=maps['heat'][0]
    def covered(th,l):
        p=cloud(trace_maps(maps,threshold=th,min_length=l)[0])
        return cKDTree(p).query(q)[0]<=4 if len(p) else np.zeros(len(q),bool)
    final=covered(.35,12)
    loose=covered(.35,0)
    low=covered(.15,12)
    peak=np.zeros(len(q))
    for dy in range(-4,5):
        for dx in range(-4,5):
            xx=x[0]+dx;yy=y[0]+dy
            ok=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)&((xx-q[:,0])**2+(yy-q[:,1])**2<=16)
            peak[ok]=np.maximum(peak[ok],heat[yy[ok],xx[ok]])
    scores={k:a@coef[k] for k,a in feats.items()}
    scores['head']=heat[y,x]
    scores['gray']=rgb[y,x]@[.299,.587,.114]
    res={k:np.where(valid[1:],(a[0]>a[1:])+.5*(a[0]==a[1:]),0).sum(0) for k,a in scores.items()}
    res['pairs']=valid[1:].sum(0)
    res['contrast']=np.where(valid[1:],abs(scores['gray'][0]-scores['gray'][1:]),0).sum(0)
    res.pop('gray')
    b=0
    for i,j,points,_ in frags:
        e=b+len(points)
        ref=refs[d['image_id']]['fragments'][len([f for f in frags if f[:2]<(i,j)])]
        assert final[b:e].sum()==ref['covered4'] and len(points)==ref['points']
        # Conservative facade interiors for 063014, approximate and not semantic labels.
        facade=((q[:,0]<80)&(q[:,1]>430))|((q[:,0]>330)&(q[:,1]>365))|((q[:,0]>165)&(q[:,1]>540))|((q[:,0]>218)&(q[:,1]>470))
        for region,area in [('all',np.ones(len(q),bool))]+([('facade',facade),('outside',~facade)] if '063014' in d['image_id'] else []):
            idx=area.copy();idx[:b]=False;idx[e:]=False
            if not idx.any():continue
            lost=idx&~final
            row=dict(seed=s,image=d['image_id'],i=i,j=j,region=region,short=length(points)<120,n=idx.sum(),miss=lost.sum(),
                length_loss=(lost&loose).sum(),weak=(lost&~loose&(peak<.35)).sum(),trace=(lost&~loose&(peak>=.35)).sum(),
                recover015=(lost&low).sum(),newloss015=(idx&final&~low).sum(),peak_sum=peak[lost].sum(),below015=(lost&(peak<.15)).sum())
            for label,mask in [('miss_',lost),('hit_',idx&final)]:
                for k,a in res.items():row[label+k]=a[mask].sum()
            rows.append(row)
        b=e
rows=[]
for s in range(3):
    set_seed(s)
    folder=base/f'seed{s}/full_mask'
    model=LocalDetector(False)
    weights=torch.load(folder/'fine_phase2.pt',map_location='cpu',weights_only=True)
    assert state_digest(weights)==read(folder/'train_summary.json')['final_state_sha256']
    model.load_state_dict(weights);model.cuda().eval()
    refs={r['image_id']:r for r in read(folder/'val/rows.json')}
    cache={}
    model.backbone.relu.register_forward_hook(lambda m,a,o:cache.update(early=o.detach()))
    model.fuse.register_forward_hook(lambda m,a,o:cache.update(decoder=a[0][:,:48].detach(),raw=a[0][:,48:].detach(),fused=o.detach()))
    dims=dict(early=64,decoder=48,raw=16,fused=32)
    gram={k:np.zeros((v,v)) for k,v in dims.items()}
    rhs={k:np.zeros(v) for k,v in dims.items()}
    for d in docs['train']:
        if d['instances']:run(d,True)
    coef={k:np.linalg.solve(g+np.eye(len(g))*.01*np.trace(g)/len(g),rhs[k]) for k,g in gram.items()}
    print('train-only paired probes',s,flush=True)
    for d in docs['val']:
        if d['instances']:run(d,False)
    with (out/'fragments.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('verified',s,len(rows),flush=True)

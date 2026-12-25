from b0_freeze import set_seed,state_digest
from integrity import *
from local_model import LocalDetector,predict_maps
from local_focus import cloud
from local_graph import trace_maps
import torch
from scipy.ndimage import map_coordinates
docs=load_documents()[0]
rows=[]
for s in range(3):
    set_seed(s)
    m=LocalDetector(False)
    folder=base/f'seed{s}/full_mask'
    weights=torch.load(folder/'fine_phase2.pt',map_location='cpu',weights_only=True)
    assert state_digest(weights)==read(folder/'train_summary.json')['final_state_sha256']
    m.load_state_dict(weights);m.cuda().eval()
    for split,idx in [('val',7),('train',19),('train',20)]:
        d=docs[split][idx];name=d['image_id']
        assert name.split('_')[1] in ['063014','033015','040014']
        rgb=np.array(Image.open(d['image_path']).convert('RGB'))
        gray=rgb@[.299,.587,.114]
        for mode in ['base','raw_blur','decoder_blur']:
            def blur(a):return torch.nn.functional.avg_pool2d(a,5,1,2,count_include_pad=False)
            def hook(module,args):
                a=args[0];z,r=a[:,:48],a[:,48:]
                return (torch.cat([blur(z) if mode=='decoder_blur' else z,blur(r) if mode=='raw_blur' else r],1),)
            h=m.fuse.register_forward_pre_hook(hook)
            maps=predict_maps(m,rgb);h.remove()
            p=cloud(trace_maps(maps)[0])
            if split=='val' and mode=='base':assert np.allclose(p,cloud(pred(d,s)))
            if split=='val' and mode=='base':np.save(out/f'heat{s}.npy',maps['heat'][0])
            for i,j,g in gt(d):
                x,y=g.T
                region=((x<80)&(y>430))|((x>330)&(y>365))|((x>165)&(y>540))|((x>218)&(y>470))
                t=np.gradient(g,axis=0);n=t[:,::-1]*[-1,1]/np.linalg.norm(t,axis=1)[:,None].clip(.001)
                sample=lambda a,off:map_coordinates(a,(g+n*off).T[::-1],order=1,mode='nearest')
                delta=(sample(gray,4)+sample(gray,-4))/2-sample(gray,0)
                heat=sample(maps['heat'][0],0)
                hit=cKDTree(p).query(g)[0]<=4 if len(p) else np.zeros(len(g),bool)
                for reg,mask in [('building',region),('other',~region)]:
                    if mask.any():rows.append(dict(image=name,split=split,seed=s,mode=mode,i=i,region=reg,n=mask.sum(),hit=hit[mask].sum(),contrast=np.abs(delta[mask]).sum(),dark=(delta[mask]>0).sum(),heat=heat[mask].sum()))
write('building',rows)
for name in sorted(set(r['image'] for r in rows)):
 for sel in ['all','same']:
    for reg in ['building','other']:
        for mode in ['base','raw_blur','decoder_blur']:
            a=[r for r in rows if r['image']==name and r['region']==reg and r['mode']==mode and (sel=='all' or r['i']==0)]
            N=sum(r['n'] for r in a)
            if N:print(name[9:15],sel,reg,mode,N,*[round(sum(r[k] for r in a)/N,3) for k in ['hit','heat','contrast','dark']])


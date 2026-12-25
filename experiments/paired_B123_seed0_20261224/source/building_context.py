from b0_freeze import set_seed
from integrity import *
from local_model import LocalDetector,predict_maps
from local_focus import cloud
from local_graph import trace_maps
from scipy.ndimage import gaussian_filter,map_coordinates
import torch
d=load_documents()[0]['val'][7];rgb=np.asarray(Image.open(d['image_path']).convert('RGB'))
g=gt(d)[0][2]
x,y=g.T;reg=((x<80)&(y>430))|((x>330)&(y>365))|((x>165)&(y>540))|((x>218)&(y>470))
yy,xx=np.indices(rgb.shape[:2]);dist=cKDTree(np.concatenate([a for i,j,a in gt(d)])).query(np.stack([xx,yy],-1))[0]
smooth=gaussian_filter(rgb.astype(float),(5,5,0))
rows=[]
for s in range(3):
    set_seed(s);m=LocalDetector(False)
    m.load_state_dict(torch.load(base/f'seed{s}/full_mask/fine_phase2.pt',map_location='cpu',weights_only=True));m.cuda().eval()
    for mode in ['original','outside16','outside8','outside4','control']:
        if mode=='original':a=rgb
        else:
            field=np.roll(dist,150,axis=1) if mode=='control' else dist
            r=8 if mode=='control' else int(mode[7:])
            weight=np.clip((field-r)/6,0,1)[:,:,None]
            if mode=='control':weight*=np.clip((dist[:,:,None]-8)/6,0,1)
            a=np.rint(rgb*(1-weight)+smooth*weight).astype('uint8')
            assert np.array_equal(a[dist<=r],rgb[dist<=r])
        maps=predict_maps(m,a);paths=cloud(trace_maps(maps)[0]);hit=cKDTree(paths).query(g)[0]<=4
        heat=map_coordinates(maps['heat'][0],[y,x],order=1)
        for key,b in [('facade',reg),('other',~reg)]:
            rows.append(dict(seed=s,mode=mode,region=key,n=b.sum(),covered=hit[b].sum(),heat=heat[b].mean()))
write('context',rows)
for r in rows:
    if r['region']=='facade':print(r['seed'],r['mode'],r['covered'],r['heat'])


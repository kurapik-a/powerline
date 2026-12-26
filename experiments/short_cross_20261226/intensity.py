from features import *
import cv2
from scipy.spatial import cKDTree
from local_graph import length
rgb=make_rgb()
for f in sorted((D/'L40').glob('M4A*_1854*.pkl')):
    d,cuts,ps,_,_=load(f)
    reg=f.name.split('_')[0]
    if 'Spacer' not in reg:continue
    for k,c in enumerate(cuts):
        z=np.array(c['left_stub']);v=z[-1]-z[0];v/=np.linalg.norm(v)
        normal=np.array([-v[1],v[0]])
        grid=z[:,None,:]+np.arange(-8,9)[None,:,None]*normal
        for key in ('val',reg):
            vals=cv2.remap(rgb[key,d['image_id']],grid.astype('float32'),None,cv2.INTER_LINEAR).mean(2)
            print(k,key,'mean',vals.mean(0).round().astype(int),'min',vals.min(0).round().astype(int))
    for group in ('L41','L42','C00'):
        for f in sorted((D/group).glob('M4A*_1854*.pkl')):
            d,cuts,ps,_,_=load(f)
            _,_,w,_=load(W/group/f.name)
            x=assign(cuts,ps,sample_line);y=assign(cuts,ps+w,sample_line)
            for i,(a,b) in enumerate(zip(x,y)):
                if min(a)<0<=min(b):
                    print(group,f.name[:9],i,a,b,[(np.round(p[0]),np.round(p[-1]),round(length(p),1)) for p in [(ps+w)[z//2] for z in b]])

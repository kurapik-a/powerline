from inspect_cases import *
from policy import proposals,propose_free,choose
from PIL import Image
import cv2
import pandas as pd
def make_rgb():
    _,va=old.load_confirmed_docs()
    ss,_=old.build_m4a_suite(va)
    rgb={('val',d['image_id']):np.asarray(Image.open(d['image_path']).convert('RGB')) for d in va}
    rgb.update({(reg,i):z[0] for reg,t in ss.items() for i,z in t.items()})
    return rgb
def texture(rgb,a,b,ds):
    p=g.compute_physcat_bridge_v3(ds[a],ds[b],n_samples=51)['bezier_pts']
    u=p[-1]-p[0]
    v=np.array([-u[1],u[0]])/max(np.linalg.norm(u),1.)
    xy=p[15:36,None,:]+np.arange(-5,6)[None,:,None]*v
    band=cv2.remap(rgb,xy.astype(np.float32),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).mean(2)
    return np.std(band),np.ptp(band),np.mean(np.abs(np.diff(band,axis=0)))
if __name__=='__main__':
    rgb=make_rgb()
    rows=[]
    for f in sorted(D.glob('???/edges.json')):
        for r in json.loads(f.read_text()):
            if r['arm']!='A4':continue
            reg,i=r['reg'],r['image']
            d,cuts,ps,_,cand=load(f.parent/(reg+'_'+i+'.pkl'))
            base={tuple(e):True for e in r['edges']}
            curve=proposals(cand[-1])
            ok=propose_free(cand,base,'none',curve)
            sel=choose(base,ok,len(ps))
            for (a,b),z in curve.items():
                hit=[a,b] in r['slots'] or [b,a] in r['slots']
                if not hit and (a,b) not in ok:continue
                x,y=r['owners'][a//2],r['owners'][b//2]
                std,span,grad=texture(rgb[reg,i],a,b,cand[-1])
                rows.append(dict(group=f.parent.name,reg=reg,i=i,a=a,b=b,hit=hit,label='?' if min(x,y)<0 else ('Y' if x==y else 'N'),sel=(a,b) in sel,score=z[-1],std=std,span=span,grad=grad,pa=z[0][0],pb=z[1][0]))
    old.write_csv(N/'texture.csv',rows)

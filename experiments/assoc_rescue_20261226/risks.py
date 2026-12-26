from inspect_cases import *
from scipy.spatial import cKDTree
from policy import *
import pandas as pd
rows=[]
for f in sorted(D.glob('???/edges.json')):
    for r in json.loads(f.read_text()):
        if r['arm']!='A4' or r['reg']!='val':continue
        doc,cuts,ps,_,cand=load(f.parent/('val_'+r['image']+'.pkl'))
        es,V,dd,X,br,ds=cand
        base={tuple(e):1 for e in r['edges']}
        opts=propose_free(cand,base,'evidence',{})
        sel=choose(base,opts,len(ps))
        for a,b in sel:
            i,j=r['owners'][a//2],r['owners'][b//2]
            label='?' if min(i,j)<0 else ('Y' if i==j else 'N')
            k=es.index((a,b))
            v=V[k];x=X[k]
            mask=[z for t,z in enumerate(ps) if t not in (a//2,b//2)]
            near=cKDTree(np.concatenate(mask)).query([ds[a]['pos'],ds[b]['pos']])[0] if mask else [999]*2
            rows.append(dict(group=f.parent.name,im=r['image'][:12],a=a,b=b,old=int((a,b) in base),label=label,d=dd[k],par=1-v[0],cos=1-v[1],lat=v[3]*10,heat=x[1],rms=v[6],step=v[7]*4,md=min(near),mx=max(near),l1=min(len(ps[a//2]),len(ps[b//2])),l2=max(len(ps[a//2]),len(ps[b//2]))))
old.write_csv(N/'risks.csv',rows)
print(pd.DataFrame(rows).query("label=='N'").round(2).to_string(index=False))

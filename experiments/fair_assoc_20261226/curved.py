"""Where did high-sag spans drop out? Do not add oracle edges to predictions."""
from prepare import load,D,old,np
import pandas as pd,json
curved=pd.read_csv(D/'cut_curvature.csv')
curved=curved[curved.mid>=.8]
rows=[]
for f in sorted(D.glob('???/edges.json')):
    out=f.parent
    bundle,_=load(out/'train.pkl')
    for r in json.loads(f.read_text()):
        if r['arm']!='A4':continue
        subset=curved[(curved.reg==r['reg'])&(curved.image==r['image'])]
        if subset.empty:continue
        d,cuts,paths,_,cand=load(out/(r['reg']+'_'+r['image']+'.pkl'))
        edges,V,dist,*_=cand
        probs=bundle['link_model'].predict_proba(V,dist)
        for c in subset.itertuples():
            a,b=sorted(r['slots'][c.cut])
            idx=next((i for i,e in enumerate(edges) if sorted(e)==[a,b]),None)
            prob=None if idx is None else float(probs[idx])
            tau=float(bundle['tau_link'])
            if a<0:stage='unmatched'
            elif a//2==b//2:stage='continuous'
            elif idx is None:stage='no_candidate'
            elif prob<=max(.32,tau-.12):stage='below_floor'
            elif [a,b] not in r['direct']:stage='not_selected'
            else:stage='direct'
            rows.append(dict(front=r['front'],seed=r['seed'],reg=c.reg,image=c.image,cut=c.cut,
                             sag=c.mid,stage=stage,prob=prob,tau=tau))
assert len(rows)==6*len(curved)
old.write_csv(D/'curved_attrition.csv',rows)
print(pd.crosstab(pd.DataFrame(rows).front,pd.DataFrame(rows).stage))

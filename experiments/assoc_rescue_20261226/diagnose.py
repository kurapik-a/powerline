from inspect_cases import *
from collections import Counter
import pandas as pd
rows=[]
for f in sorted(D.glob('???/edges.json')):
    b,data=load(f.parent/'train.pkl')
    for rec in json.loads(f.read_text()):
        if rec['arm']!='A4' or rec['reg']!='val':continue
        d,_,ps,leg,(es,V,dd,X,br,ds)=load(f.parent/('val_'+rec['image']+'.pkl'))
        used=set(sum(rec['edges'],[]))
        own=rec['owners']
        for (a,z),v,x,p in zip(es,V,X,b['link_model'].predict_proba(V,dd)):
            if a in used or z in used:continue
            i,j=own[a//2],own[z//2]
            label='unknown' if min(i,j)<0 else 'same' if i==j else 'cross'
            rows.append(dict(id=rec['image'],label=label,dist=80*v[2],par=1-v[0],cos=1-v[1],lat=v[3]*10,rms=v[6],step=v[7]*4,heat=x[1],p=p))
x=pd.DataFrame(rows)
print(pd.crosstab(pd.cut(x.dist,[-1,1,2,3,5,10,20,30,50,100]),x.label))
print(x[x.dist<20].groupby('label').median(numeric_only=True))
print(x[(x.dist<12)&(x.label=='cross')].round(2).to_string(index=False)[:950])
print(x[(x.dist<12)&(x.label=='same')].round(2).to_string(index=False)[:950])

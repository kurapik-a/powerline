from inspect_cases import *
import pandas as pd
cur=pd.read_csv(D/'curved_attrition.csv')
for f in sorted(D.glob('???/*_1854*.pkl')):
    doc,cuts,ps,leg,(edges,V,dist,X,br,ds)=load(f)
    reg=f.name.split('_')[0]
    for i,(a,b) in enumerate(assign(cuts,ps,sample_line)):
        if min(a,b)<0 or i not in cur[cur.reg==reg].cut.values:continue
        d,ca,cb,par,la,lb=geom(a,b,ds)
        print(f.parent.name,reg[4],i,a,b,np.round([d,ca,cb,par,la,lb],2),len(ps[a//2]),len(ps[b//2]))

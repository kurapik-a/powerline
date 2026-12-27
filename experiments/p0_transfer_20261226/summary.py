from pathlib import Path
import pandas as pd
import numpy as np
o=Path(__file__).resolve().parent
df=pd.concat([pd.read_csv(p) for p in o.glob('*_result.csv')])
df['arm']=df.tag.str[:-1]
df['seed']=df.tag.str[-1].astype(int)
keys=['arm','reg','unit','mode']
a=df.groupby(keys+['seed']).sum(numeric_only=True)
a['inst']=200*a.itp/(2*a.itp+a.ifp+a['ifn'])
a['edge']=200*a.tp/(2*a.tp+a.fp+a.fn)
a['cwsr']=100*a.cross/(a.same+a.cross)
a['unk']=100*a.unknown/a.links
a['point']=200*a.p*a.r/(a.p*a.ngt+a.r*a.npred)
a=a[['inst','edge','cwsr','unk','point','same','cross','unknown','itp','ifp','ifn','links']]
a.to_csv(o/'per_seed.csv')
m=a.groupby(keys).mean().round(2)
m.join(a.groupby(keys).std().round(2),rsuffix='_sd').to_csv(o/'means.csv')
u=pd.read_csv(o/'ext_coverage.csv',dtype={'id':str})
u['arm']=u.tag.str[:-1]
v=u.groupby(['arm','unit','mode','tag']).sum(numeric_only=True)
v['cwsr']=100*v.cross/(v.same+v.cross)
v.to_csv(o/'coverage_per_seed.csv')
v.groupby(['arm','unit','mode']).mean().round(2).to_csv(o/'coverage_mean.csv')
assert len(a)==468 and len(df)==7878 and len(u)==1716
for (_,unit,mode,tag),row in v.iterrows():
    r=a.loc[(tag[:-1],'ext',unit,mode,int(tag[-1]))]
    assert all(r[k]==row['v_'+k] for k in ('same','cross','unknown'))
print('All 468 seed-level rows checked for completeness and 156 external link summaries reconciled.')


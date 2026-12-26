from pathlib import Path
import pandas as pd, numpy as np
o=Path(__file__).resolve().parent
df=pd.read_csv(o/'metrics.csv')
assert len(df)==488 and len(df.drop_duplicates(['id','model','input']))==488
a=df[df.model=='A'].copy()
l=df[df.model=='L4'].copy()
assert np.array_equal(a.id.values,l.id.values)
a['extra']=a.instances+a.visible+a.hidden-l.instances.values
a['longer']=a.max_arc>l.max_arc.values+1
a['linked']=a.visible+a.hidden>0
a['reduced']=a.instances<l.instances.values
a['gain']=a.max_arc-l.max_arc.values
assert (a.extra>=0).all()
res=df.groupby(['category','input','model']).agg(n=('id','size'),empty=('instances',lambda x:(x==0).sum()),med_count=('instances','median'),med_length=('arc_px','median'),med_longest=('max_arc','median'),total=('instances','sum')).round(1)
print(res)
res.to_csv(o/'summary.csv')
pairs=a.groupby(['category','input'])[['visible','hidden','extra','longer','linked','reduced']].sum()
print(pairs)
pairs.to_csv(o/'links.csv')
print(a.nlargest(6,'gain')[['id','input','gain']])
print(df[df.instances==0].groupby(['model','input']).id.apply(list).to_dict())
print(df.pivot_table(index='id',columns=['input','model'],values='instances',aggfunc='sum').iloc[39:].to_string())


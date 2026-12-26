"""Conservative sensitivity treating every edge touching a labeled gap tip as in scope."""
import pandas as pd,json
from pathlib import Path
D=Path(__file__).resolve().parent
rows=[]
for file in sorted(D.glob('???/edges.json')):
    for rec in json.loads(file.read_text()):
        if rec['reg']=='val':continue
        tips=set()
        targets=set()
        for a,b in rec['slots']:
            if a>=0 and b>=0:
                if a//2==b//2:continue
                targets.add(tuple(sorted((a,b))))
            tips.update(i for i in (a,b) if i>=0)
        selected={tuple(e) for e in rec['edges']}
        actual={e for e in selected if set(e)&tips}
        scoped={e for e in selected if set(e)<=tips}
        hit=actual&targets
        assert hit=={tuple(e) for e in rec['direct']}
        rows.append(dict(front=rec['front'],seed=rec['seed'],arm=rec['arm'],reg=rec['reg'],
                         true_edges=len(targets),touch=len(actual),inside=len(scoped),tp=len(hit)))
df=pd.DataFrame(rows).groupby(['front','seed','arm','reg'],as_index=False).sum()
assert len(df)==6*17*3
df['touch_f1']=200*df.tp/(df.true_edges+df.touch)
df['inside_f1']=200*df.tp/(df.true_edges+df.inside)
df.to_csv(D/'scope.csv',index=False)
print(df[df.arm.isin(['A1','A3','A4'])].groupby(['front','arm','reg'])[['inside_f1','touch_f1']].mean().round(2))

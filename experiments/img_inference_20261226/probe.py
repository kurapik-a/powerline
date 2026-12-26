from pathlib import Path
import csv,json,numpy as np
o=Path(__file__).resolve().parent
rows=[]
for model in ['L4','A','B0','C0']:
 for tag in ['native','864']:
    subset=[]
    for i in range(1,13):
        src=o/f"pred/{i:02}_{tag}_{'L4' if model=='A' else model}.json"
        if not src.exists():break
        rec=json.loads(src.read_text())
        groups=[[((np.array(p)+.5)*[1920,1080]/rec['size']-.5) for p in g] for g in rec[model]['groups']]
        def hits(y,x0,x1):
            ids=set()
            for j,g in enumerate(groups):
                for p in g:
                    a,b=p[:-1],p[1:]
                    use=(a[:,1]>y)!=(b[:,1]>y)
                    a,b=a[use],b[use]
                    x=a[:,0]+(b[:,0]-a[:,0])*(y-a[:,1])/(b[:,1]-a[:,1])
                    if np.any((x>=x0)&(x<x1)):ids.add(j)
            return ids
        text=any(np.any((p[:,0]<480)&(p[:,1]<125)) for g in groups for p in g)
        counts=[]
        for lo,hi in [(700,960),(960,1280)]:
            a,b=hits(45,lo,hi),hits(290,lo,hi)
            counts.extend([len(a),len(b),len(a&b)])
        rows.append([i,model,tag,int(text),*counts])
        subset.append([int(text),*counts])
    if len(subset)==12:print(model,tag,np.sum(subset,axis=0))
with (o/'probe.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['id','model','input','text_hit','L45','L290','Lboth','R45','R290','Rboth'],*rows])


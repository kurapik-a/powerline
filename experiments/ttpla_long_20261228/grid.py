"""Pure CPU validation sweep on exact bitmaps; never reads a test mask."""
from pathlib import Path
import sys,json,csv,os
from concurrent.futures import ProcessPoolExecutor
L=Path(__file__).resolve().parent
E=L.parent
B=E/'ttpla_extra_20261227'
P=E/'p0_transfer_20261226'
C=P/'ttcache'
sys.path[:0]=[str(B),str(C/'vendor')]
import numpy as np,cv2
import metrics as q
cv2.setNumThreads(1)
ARMS=['yolact','mask','seg']
EPOCHS=[2,4,6,8,10,12]
def scores(arm):return [.05,.15,.25,.35,.5] if arm!='seg' else [0.]
def points(arm):return [(s,m) for s in scores(arm) for m in [.15,.25,.35,.5]]
def default(arm):return (.5 if arm!='seg' else 0.,.35)
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def dump(f,data):
    t=f.with_suffix('.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf-8')
    t.replace(f)
def savecsv(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def csvload(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def path(arm,ep):
    return B/arm/'final.pt' if ep==2 else L/arm/f'epoch{ep}.pt'
def tag(arm,ep):return L/'cache'/arm/f'v{ep:02}'
def work(job):
    sub,key=job
    a=np.load(C/(key+'.npy'))
    mask=a[:,:,3];valid=a[:,:,4]==0;sk=a[:,:,5]
    rows=[]
    cache={}
    packed=np.load(sub/(key+'.npy'))
    for v in packed:
        key0=v.tobytes()
        if key0 in cache:
            rows.append(rows[cache[key0]])
            continue
        cache[key0]=len(rows)
        b=np.unpackbits(v).reshape(mask.shape)
        ps=q.trace_prob_skeleton(b,.5,12.)
        r=q._score_one(ps,mask,sk,np.zeros_like(mask),1.)
        r.update(key=key,inter=int((b&(mask>0)&valid).sum()),union=int(((mask>0)|b)[valid].sum()))
        rows.append(r)
    return rows
def summarize(rows,arm,ep,s,m):
    t=q._agg_run(rows,'val',arm,0,'864')
    cab=[r for r in rows if r['has_cable']]
    total=lambda k:sum(r[k] for r in cab)
    p=total('ms4')/max(1,total('n_pred_pts'));r=total('gr4')/total('n_gt_skel')
    f=200*p*r/max(1.e-9,p+r)
    assert round(f,2)==t['skel_f1_4'] or abs(f-t['skel_f1_4'])<=.00501
    return dict(arm=arm,epoch=ep,score=s,pixel=m,f1=round(f,7),precision=round(100*p,6),recall=round(100*r,6),
        iou=round(100*sum(z['inter'] for z in rows)/sum(z['union'] for z in rows),7),
        no_paths=sum(z['n_paths']==0 for z in cab),empty_paths=t['empty_fp_paths'],empty_arc=t['empty_fp_arc_864'])
def choose(rr,k):
    return max(rr,key=lambda r:(r[k],-r['empty_arc'],-r['epoch'],r['score'],r['pixel']))
def scan(pool,arm,ep):
    sub=tag(arm,ep)
    keys=[r['key'] for r in read(P/'ttmanifest.json')['val']]
    assert len(keys)==109 and len(set(keys))==109
    aa=list(pool.map(work,[(sub,k) for k in keys],chunksize=2))
    rr=[];allrows=[]
    for j,(sc,px) in enumerate(points(arm)):
        rows=[r[j] for r in aa]
        rr.append(summarize(rows,arm,ep,sc,px))
        allrows.extend([dict(score=sc,pixel=px,**r) for r in rows])
    fixed=rr[points(arm).index(default(arm))]
    if ep==2:
        r=read(B/arm/'val.json')
        assert abs(fixed['f1']-r['skel_f1_4'])<.0051,(r,fixed)
    best=choose(rr,'f1');iou=choose(rr,'iou')
    print('VAL',arm,ep,'default',fixed['f1'],'opt',best['f1'],best['score'],best['pixel'],'IoU',iou['iou'],flush=True)
    savecsv(L/arm/f'val_{ep:02}.csv',allrows)
    dump(L/arm/f'grid_{ep:02}.json',rr)
    return rr
def select(arm):
    curve=[];sweep=[]
    for ep in EPOCHS:
        f=L/arm/f'grid_{ep:02}.json'
        if not f.exists():continue
        rr=read(f);sweep.extend(rr)
        best=choose(rr,'f1');iou=choose(rr,'iou');fixed=rr[points(arm).index(default(arm))]
        curve.append(dict(**best,default_f1=fixed['f1'],max_iou=iou['iou'],iou_score=iou['score'],iou_pixel=iou['pixel']))
    savecsv(L/arm/'curve.csv',curve)
    savecsv(L/arm/'grid.csv',sweep)
    if len(curve)==len(EPOCHS):return choose(curve,'f1')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=7) as pool:
        for arm in ARMS:
            for ep in EPOCHS:
                if (tag(arm,ep)/'ready.json').exists() and not (L/arm/f'grid_{ep:02}.json').exists():scan(pool,arm,ep)
            if (L/arm/'grid_02.json').exists():select(arm)


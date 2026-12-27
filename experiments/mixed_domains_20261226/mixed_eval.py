from mix_train import M,P,K,A,B,digest
from pathlib import Path
import time
from ttfit import *
sys.path[:0]=[str(C/'vendor'),str(E/'ttpla_zeroshot_20261226')]
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as masklib
from eval_ttpla_zeroshot import _score_one,_agg_run
from scipy.spatial import cKDTree
from links import csvout
def rle(xs,ys):
    v=np.sort(xs*2160+ys)
    ends=np.flatnonzero(np.diff(v)!=1)
    lo=np.r_[v[0],v[ends+1]]
    hi=np.r_[v[ends]+1,v[-1]+1]
    counts=np.r_[np.column_stack([lo-np.r_[0,hi[:-1]],hi-lo]).ravel(),8294400-hi[-1]]
    return masklib.frPyObjects(dict(counts=counts.tolist(),size=[2160,3840]),2160,3840)
def proposals(m,ps,iid):
    if not ps:return []
    heat=m['heat'][0]
    pts=np.concatenate(ps)
    ids=np.repeat(np.arange(len(ps)),[len(p) for p in ps])
    y,x=np.nonzero(heat>=.5)
    dist,idx=cKDTree(pts).query(np.column_stack([x,y]))
    canvas=np.zeros_like(heat,dtype=np.int32)
    good=dist<=3
    canvas[y[good],x[good]]=ids[idx[good]]+1
    # Assign each original pixel to the containing model cell.
    ymap=np.floor((np.arange(2160)+.5)*.225).astype(int)
    xmap=np.floor((np.arange(3840)+.5)*.225).astype(int)
    cy,cx=np.nonzero(canvas)
    if not len(cy):return []
    x0=np.ceil(cx/.225-.5).astype(int);y0=np.ceil(cy/.225-.5).astype(int)
    xx=x0[:,None]+np.tile(np.arange(5),5)
    yy=y0[:,None]+np.repeat(np.arange(5),5)
    valid=(xx<3840)&(yy<2160)&(xmap[xx.clip(0,3839)]==cx[:,None])&(ymap[yy.clip(0,2159)]==cy[:,None])
    labels=np.broadcast_to(canvas[cy,cx,None],valid.shape)[valid]
    xx=xx[valid];yy=yy[valid]
    out=[]
    for k in np.unique(labels):
        take=labels==k
        rm=rle(xx[take],yy[take])
        assert int(masklib.area(rm))==int(take.sum())
        path=np.rint(ps[k-1]).astype(int)
        conf=heat[path[:,1],path[:,0]].mean()*min(1,len(path)/80)**.25
        rm['counts']=rm['counts'].decode()
        out.append(dict(image_id=iid,category_id=1,score=float(conf),segmentation=rm))
    return out
def evaluate(model,rs,split,name):
    gt=COCO()
    images=[];anns=[];rows=[];preds=[]
    for rec in rs:
        iid=rec['image_id']
        images.append(dict(id=iid,width=3840,height=2160))
        for cat,poly in zip(rec['annotations']['category_id'],rec['annotations']['segmentation']):
            if cat!=1 or len(poly)<6:continue
            rr=masklib.frPyObjects([poly],2160,3840)[0]
            anns.append(dict(id=len(anns)+1,image_id=iid,category_id=1,segmentation=[poly],bbox=masklib.toBbox(rr).tolist(),area=float(masklib.area(rr)),iscrowd=0))
        a=np.load(C/(rec['key']+'.npy'))
        rgb=np.ascontiguousarray(a[:,:,:3]);mask=a[:,:,3];valid=a[:,:,4]==0;sk=a[:,:,5]
        m=predict_maps(model,rgb)
        paths,_=trace_maps(m,.35,12)
        row=_score_one(paths,mask,sk,np.zeros_like(mask),1.)
        row.update(id=iid)
        b=m['heat'][0]>=.5
        row['inter']=int((b&(mask>0)&valid).sum())
        row['union']=int(((mask>0)|b)[valid].sum())
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')
        dz=gray-cv2.blur(gray,(15,15))
        y,x=np.nonzero((sk>0)&valid)
        hit=cKDTree(np.concatenate(paths)).query(np.column_stack([x,y]))[0]<=4 if paths else np.zeros(len(x),bool)
        for pol,sel in [('bright',dz[y,x]>5),('dark',dz[y,x]<-5)]:
            row[pol]=int(sel.sum());row[pol+'_hits']=int(hit[sel].sum())
        preds.extend(proposals(m,paths,iid))
        rows.append(row)
    prefix='tt_'+split+'_'+name
    csvout(M/(prefix+'.csv'),rows)
    (K/(prefix+'_pred.json')).write_text(json.dumps(preds))
    gt.dataset=dict(info={},images=images,annotations=anns,categories=[dict(id=1,name='cable')]);gt.createIndex()
    dt=gt.loadRes(preds)
    stat=_agg_run(rows,prefix,name,0,'864')
    for k in ['tower_fp_arc_per_img','tower_fp_pt_pct']:stat.pop(k,None)
    for typ in ('segm','bbox'):
        ev=COCOeval(gt,dt,typ)
        ev.evaluate();ev.accumulate();ev.summarize()
        for k,n in enumerate(['AP','AP50','AP75']):stat[typ+n]=100*ev.stats[k]
    def tot(k):return sum(a[k] for a in rows)
    for pol in ['bright','dark']:stat[pol]=100*tot(pol+'_hits')/tot(pol)
    stat['IoU']=100*tot('inter')/tot('union')
    write(M/(prefix+'.json'),stat)
    print(stat,flush=True)

def ensure_data():
    info=read(M/'inputs.json')
    assert sha(A)==info['base'] and sha(B)==info['transfer']
    assert sha(P/'ttmanifest.json')==info['manifest']
    for arm in 'CDE':
        assert sha(M/f'{arm}.pt')==read(M/f'{arm}.json')['weight']
        l=[json.loads(row) for row in (M/f'{arm}.jsonl').read_text().splitlines()]
        assert len(l)==362 and [r['step'] for r in l]==list(range(1,363)) and not any(r['skip'] for r in l)
    assert read(M/'D.json')['plan']==read(M/'E.json')['plan']
def weights(arm):
    net=model0()
    if arm!='A':
        sd=torch.load(B if arm=='B' else M/f'{arm}.pt',weights_only=True,map_location='cpu')
        if arm!='B':assert state_digest(sd)==read(M/f'{arm}.json')['state']
        net.load_state_dict(sd)
    return net.eval()
def suite():
    tr,va=old.load_confirmed_docs()
    assert digest(va)==read(M/'inputs.json')['val22']
    for d in va:yield 'val',d['image_id'],np.array(Image.open(d['image_path']).convert('RGB')),d,[]
    su,_=old.build_m4a_suite(va)
    for reg,part in su.items():
        for iid,(rgb,d,cuts) in part.items():yield reg,iid,rgb,d,cuts
def local_cache(arm):
    net=weights(arm)
    dest=K/arm
    dest.mkdir(exist_ok=True)
    for reg,i,rgb,d,cuts in suite():
        f=dest/f'{reg}_{i}.pkl'
        if f.exists():continue
        m=predict_maps(net,rgb)
        save(f,m)
    print('ready',arm,flush=True)
if __name__=='__main__':
    ensure_data()
    for arm in 'DECB':
        local_cache(arm)
    ds=index()
    for split in ('val','test'):
        for arm in 'CDE':
            if (M/f'tt_{split}_{arm}.json').exists():continue
            net=weights(arm)
            evaluate(net,ds[split],split,arm)
            del net


"""Only run after validate.py has frozen the full comparison."""
from predict import *
import evaluate as ev
import contextlib
from scipy.spatial import cKDTree
from datetime import datetime
q=ev.q

def coco_gt(records):
    gt=ev.COCO();images=[];anns=[]
    for r in records:
        iid=r['image_id']
        images.append(dict(id=iid,width=3840,height=2160))
        for cat,poly in zip(r['annotations']['category_id'],r['annotations']['segmentation']):
            if cat!=1 or len(poly)<6:continue
            rr=ev.mu.frPyObjects([poly],2160,3840)[0]
            anns.append(dict(id=len(anns)+1,image_id=iid,category_id=1,segmentation=[poly],
                             bbox=ev.mu.toBbox(rr).tolist(),area=float(ev.mu.area(rr)),iscrowd=0))
    gt.dataset=dict(info={},images=images,annotations=anns,categories=[dict(id=1,name='cable')])
    return gt

def proposals(arm,iid,out,pp,ps):
    if arm=='seg':
        masks=q._proposals_from_prob(pp[0.],ps,iid)
        boxes=[dict(image_id=iid,category_id=1,score=r['score'],bbox=ev.mu.toBbox(r['segmentation']).tolist()) for r in masks]
        return masks,boxes
    masks=[];boxes=[]
    if out is None:return masks,boxes
    box,score,ms=out
    for b,c,m in zip(box.cpu().numpy()/.225,score.cpu().numpy(),(ms>=.5).cpu().numpy()):
        if c<.05:continue
        inst=dict(image_id=iid,category_id=1,score=float(c))
        x1,y1,x2,y2=map(float,b)
        if x2>x1 and y2>y1:boxes.append(dict(**inst,bbox=[x1,y1,x2-x1,y2-y1]))
        rm=ev.to_rle(m)
        if rm is not None:masks.append(dict(**inst,segmentation=rm))
    return masks,boxes

def score(a,r,ps,b):
    rgb=a[:,:,:3];mask=a[:,:,3];valid=a[:,:,4]==0;sk=a[:,:,5]
    row=q._score_one(ps,mask,sk,np.zeros_like(mask),1.)
    row.update(id=r['image_id'],key=r['key'],inter=int((b&(mask>0)&valid).sum()),union=int(((mask>0)|b)[valid].sum()))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')
    diff=gray-cv2.blur(gray,(15,15))
    y,x=np.nonzero((sk>0)&valid)
    hit=cKDTree(np.concatenate(ps)).query(np.column_stack([x,y]))[0]<=4 if ps and len(y) else np.zeros(len(y),bool)
    for pol,sel in [('bright',diff[y,x]>5),('dark',diff[y,x]<-5)]:
        row[pol]=int(sel.sum());row[pol+'_hits']=int(hit[sel].sum())
    return row

@torch.inference_mode()
def evaluate(arm,which,cfg,lock):
    d=L/arm;finish=d/f'{which}.json'
    if finish.exists():
        assert read(finish)['lock']==lock
        return
    ep=cfg['epoch']
    assert sha(g.path(arm,ep))==cfg['weight']
    t0=time.time()
    model=net(arm,ep)
    ds,dm=g.default(arm)
    settings={'default':(ds,dm,ds,.5),'calibrated':(cfg['score'],cfg['pixel'],cfg['iou_score'],cfg['iou_pixel'])}
    rows={k:[] for k in settings}
    scores={ds,cfg['score'],cfg['iou_score']}
    masks=[];boxes=[]
    for i,r in enumerate(tt['test']):
        a=np.load(C/(r['key']+'.npy'))
        pp,out=forward(arm,model,a[:,:,:3],scores)
        traces={}
        for name,(s,m,si,mi) in settings.items():
            if (s,m) not in traces:traces[s,m]=q.trace_prob_skeleton(pp[s],m,12.)
            row=score(a,r,traces[s,m],pp[si]>=mi)
            # Joint result for the skeleton operating point, without a second threshold.
            u=pp[s]>=m;fg=a[:,:,3]>0;v=a[:,:,4]==0
            row.update(joint_inter=int((u&fg&v).sum()),joint_union=int(((u|fg)&v).sum()))
            rows[name].append(row)
        if ep!=2:
            ms,bb=proposals(arm,r['image_id'],out,pp,traces[ds,dm])
            masks.extend(ms);boxes.extend(bb)
            for name in rows:rows[name][-1].update(n_masks=len(ms),n_boxes=len(bb))
        if i%55==0:print('test',arm,which,ep,i,round(time.time()-t0,1),flush=True)
    old=read(M/arm/'test.json')
    if ep==2:
        ap={k:old[k] for k in ['segmAP','segmAP50','segmAP75','bboxAP','bboxAP50','bboxAP75','GT','masks','boxes']}
    else:
        gt=coco_gt(tt['test'])
        with (d/'test_coco.log').open('w') as f,contextlib.redirect_stdout(f):
            gt.createIndex()
            ap=ev.ap(gt,masks,'segm')
            ap.update(ev.ap(gt,boxes,'bbox'))
        ap.update(GT=len(gt.dataset['annotations']),masks=len(masks),boxes=len(boxes))
        assert ap['GT']==old['GT']
    info=dict(arm=arm,epoch=ep,weight=cfg['weight'],lock=lock,ap=ap,created=datetime.now().astimezone().isoformat())
    for name,rr in rows.items():
        assert len({r['key'] for r in rr})==len(rr)==220
        g.savecsv(d/f'{which}_{name}.csv',rr)
        st=q._agg_run(rr,which+'_'+name,arm,0,'864')
        assert st['n_cable_imgs']==217
        total=lambda k:sum(r[k] for r in rr)
        st.update(IoU=100*total('inter')/total('union'),joint_IoU=100*total('joint_inter')/total('joint_union'),
                  pixel_F1=200*total('inter')/(total('inter')+total('union')),settings=settings[name],
                  no_paths=sum(r['has_cable'] and not r['n_paths'] for r in rr))
        for k in ['bright','dark']:st[k]=100*total(k+'_hits')/total(k)
        if ep==2 and name=='default':
            assert st['skel_f1_4']==old['skel_f1_4'] and abs(st['IoU']-old['IoU'])<1e-6,(st,old)
        info[name]=st
        print(arm,which,name,st['skel_f1_4'],round(st['IoU'],2),ap['segmAP'],ap['bboxAP'],flush=True)
    g.dump(finish,info)

def main():
    f=L/'freeze.json'
    lock=sha(f);att=read(f)
    assert sha(P/'ttmanifest.json')==att['manifest'] and sha(M/'checksums.json')==att['parent']
    assert sha(M/'checksums.json')==read(M/'complete.json')['sha256']
    assert all(sha(L/k)==h for k,h in att['source'].items())
    for a in g.ARMS:
        conf=att['arms'][a]
        assert sha(L/a/'grid.csv')==conf['grid'] and sha(L/a/'curve.csv')==conf['curve']
        for which in ('short','selected'):
            assert sha(f)==lock
            evaluate(a,which,conf[which],lock)
if __name__=='__main__':main()


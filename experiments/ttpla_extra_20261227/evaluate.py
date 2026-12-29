from run import *
import metrics as q
import csv,contextlib,io
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
from scipy.spatial import cKDTree
# Original grid pixel centres mapped to their cell on the 864 x 486 grid
xi=((np.arange(3840)+.5)*.225).astype(int)
yi=((np.arange(2160)+.5)*.225).astype(int)
def to_rle(m):
    # Recreate the 4K binary mask as runs; avoid allocating a 4K bitmap per instance.
    x,y=np.nonzero(m.T)
    if not len(x):return None
    k=np.flatnonzero((np.diff(x)!=0)|(np.diff(y)>1))
    a=np.r_[0,k+1];b=np.r_[k,len(y)-1]
    cols=x[a]; starts=np.searchsorted(yi,y[a]); ends=np.searchsorted(yi,y[b]+1)
    xlo=np.searchsorted(xi,cols); xhi=np.searchsorted(xi,cols+1)
    v=xlo[:,None]+np.arange(5)
    good=v<xhi[:,None]
    lo=(2160*v+starts[:,None])[good];hi=(2160*v+ends[:,None])[good]
    ix=lo.argsort();lo=lo[ix];hi=hi[ix]
    keep=lo[1:]!=hi[:-1]
    lo=lo[np.r_[True,keep]];hi=hi[np.r_[keep,True]]
    counts=np.r_[np.column_stack([lo-np.r_[0,hi[:-1]],hi-lo]).ravel(),8294400-hi[-1]]
    return mu.frPyObjects(dict(counts=counts.tolist(),size=[2160,3840]),2160,3840)
def native(arm,model,x,iid):
    if arm=='mask':
        det=model(list(x))[0]
        result=det['boxes'],det['scores'],det['masks'][:,0]
    else:
        import yolo
        result=yolo.infer(model,x)
    prob=np.zeros((486,864),np.float32)
    masks=[];bboxes=[]
    if result is not None:
        box,score,ms=result
        assert torch.isfinite(ms).all() and torch.isfinite(box).all() and torch.isfinite(score).all()
        sel=score>=.5
        if sel.any():prob=ms[sel].amax(0).cpu().numpy()
        for b,c,m in zip(box.cpu().numpy()/.225,score.cpu().numpy(),(ms>=.5).cpu().numpy()):
            if c<.05:continue
            inst=dict(image_id=iid,category_id=1,score=float(c))
            x1,y1,x2,y2=map(float,b)
            if x2>x1 and y2>y1:bboxes.append(dict(**inst,bbox=[x1,y1,x2-x1,y2-y1]))
            rm=to_rle(m)
            if rm is not None:masks.append(dict(**inst,segmentation=rm))
    return prob,masks,bboxes
def ap(gt,preds,typ):
    if preds:dt=gt.loadRes(preds)
    else:
        dt=COCO();dt.dataset=dict(gt.dataset,annotations=[]);dt.createIndex()
    ev=COCOeval(gt,dt,typ)
    ev.evaluate();ev.accumulate();ev.summarize()
    return {typ+n:round(100*float(ev.stats[j]),5) for j,n in enumerate(['AP','AP50','AP75'])}
@torch.inference_mode()
def evaluate(arm):
    d=M/arm
    assert sha(d/'final.pt')==read(d/'train.json')['weight']
    seed()
    model=make(arm)
    model.load_state_dict(torch.load(d/'final.pt',map_location='cpu',weights_only=True))
    if arm=='mask':model.transform.min_size=(486,)
    model.cuda().eval()
    folder=M/'pred'/arm;folder.mkdir(parents=True,exist_ok=True)
    for sp in ['val','test']:
        if (d/(sp+'.json')).exists():continue
        gt=COCO();images=[];anns=[];rows=[];masks=[];boxes=[]
        t0=time.time()
        for i,r in enumerate(tt[sp]):
            iid=r['image_id'];key=r['key']
            images.append(dict(id=iid,width=3840,height=2160))
            for cat,poly in zip(r['annotations']['category_id'],r['annotations']['segmentation']):
                if cat!=1 or len(poly)<6:continue
                rr=mu.frPyObjects([poly],2160,3840)[0]
                anns.append(dict(id=len(anns)+1,image_id=iid,category_id=1,segmentation=[poly],bbox=mu.toBbox(rr).tolist(),area=float(mu.area(rr)),iscrowd=0))
            a=np.load(C/(key+'.npy'))
            rgb=np.ascontiguousarray(a[:,:,:3]);mask=a[:,:,3];valid=a[:,:,4]==0;sk=a[:,:,5]
            x=torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
            if arm=='seg':
                prob=seglogits(model,F.pad(x,(0,0,0,26),mode='reflect'))[0,0,:486].float().sigmoid().cpu().numpy()
            else:prob,ms,bb=native(arm,model,x,iid)
            assert np.isfinite(prob).all()
            ps=q.trace_prob_skeleton(prob,.35,12.)
            if arm=='seg':
                ms=q._proposals_from_prob(prob,ps,iid)
                bb=[dict(image_id=iid,category_id=1,score=r['score'],bbox=mu.toBbox(r['segmentation']).tolist()) for r in ms]
            masks.extend(ms);boxes.extend(bb)
            row=q._score_one(ps,mask,sk,np.zeros_like(mask),1.)
            b=prob>=.5
            row.update(id=iid,key=key,inter=int((b&(mask>0)&valid).sum()),union=int(((mask>0)|b)[valid].sum()),n_masks=len(ms),n_boxes=len(bb))
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')
            diff=gray-cv2.blur(gray,(15,15))
            y,x0=np.nonzero((sk>0)&valid)
            hit=cKDTree(np.concatenate(ps)).query(np.column_stack([x0,y]))[0]<=4 if ps and len(y) else np.zeros(len(y),bool)
            for pol,sel in [('bright',diff[y,x0]>5),('dark',diff[y,x0]<-5)]:
                row[pol]=int(sel.sum());row[pol+'_hits']=int(hit[sel].sum())
            rows.append(row)
            assert cv2.imwrite(str(folder/(key+'.png')),np.rint(prob*255).astype('uint8'))
            if i%50==0:print(arm,sp,i,len(masks),len(boxes),round(time.time()-t0,1),flush=True)
        assert len({r['id'] for r in rows})==len(rows)
        gt.dataset=dict(info={},images=images,annotations=anns,categories=[dict(id=1,name='cable')])
        with (d/(sp+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        st=q._agg_run(rows,arm+'_'+sp,arm,0,'864')
        with (d/(sp+'_coco.log')).open('w') as f,contextlib.redirect_stdout(f):
            gt.createIndex()
            st.update(ap(gt,masks,'segm'));st.update(ap(gt,boxes,'bbox'))
        total=lambda k:sum(r[k] for r in rows)
        for k in ['bright','dark']:st[k]=100*total(k+'_hits')/total(k)
        st.update(IoU=100*total('inter')/total('union'),pixel_F1=200*total('inter')/(total('inter')+total('union')),masks=len(masks),boxes=len(boxes),GT=len(anns))
        write(d/(sp+'.json'),st)
        print(st,flush=True)
if __name__=='__main__':
    m=np.zeros((486,864),bool);m[5:15,2:22]=True;m[30:40,14:25]=True;m[:,300]=True;m[0,0]=m[-1,-1]=True
    assert np.array_equal(mu.decode(to_rle(m)),m[yi[:,None],xi[None,:]])
    evaluate(sys.argv[1])


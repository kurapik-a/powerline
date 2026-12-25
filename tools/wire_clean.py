"""Train only. Auto-suggested local centerlines and conservative binary mask candidates."""
from wire_audit import *
import cv2,sys,shutil,math
from skimage.morphology import skeletonize
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
def chains(mask):
    sk=skeletonize(mask.astype(bool))
    y,x=np.where(sk);h,w=sk.shape
    a=np.pad(sk,1)
    links=[[] for _ in x]
    index=np.zeros(sk.shape,np.int32);index[y,x]=np.arange(len(x))
    for dx,dy in [(1,0),(1,1),(0,1),(-1,1)]:
        keep=a[y+1+dy,x+1+dx]
        if dx*dy:keep &= ~(a[y+1,x+1+dx]|a[y+1+dy,x+1])
        u=np.where(keep)[0]
        for i,j in zip(u.tolist(),index[y[u]+dy,x[u]+dx].tolist()):
            links[i].append(j);links[j].append(i)
    pts=np.stack([x,y],1);seen=set();parts=[]
    starts=[i for i,r in enumerate(links) if len(r)!=2]
    for i in starts+list(range(len(links))):
        if not links[i]:parts.append((pts[i:i+1],False,False));continue
        for j in links[i]:
            if (i,j) in seen:continue
            path=[i];u,v=i,j
            while (u,v) not in seen:
                seen.add((u,v));seen.add((v,u));path.append(v)
                if len(links[v])!=2:break
                m,n=links[v];u,v=v,m if n==u else n
            parts.append((pts[path],len(links[i])==1,len(links[v])==1))
    return parts,pts
def simplify(p):
    return cv2.approxPolyDP(p.astype('float32'),1.,False).reshape(-1,2)
def stats(p):
    q=simplify(p)
    if len(q)<3:return (0,0)
    v=np.diff(q,axis=0);L=np.linalg.norm(v,axis=1)
    a=np.degrees(np.arctan2(v[:-1,0]*v[1:,1]-v[:-1,1]*v[1:,0],(v[:-1]*v[1:]).sum(1)))
    zig=((L[1:-1]<=10)&(abs(a[:-1])>=18)&(abs(a[1:])>=18)&(a[:-1]*a[1:]<0)).sum()
    ends=0
    for z in (q,q[::-1]):
        edge=z[0]-z[1];l=np.linalg.norm(edge)
        if l>12 or l<.01:continue
        vs=np.diff(z[1:],axis=0);s=np.r_[0,np.linalg.norm(vs,axis=1).cumsum()]
        if s[-1]<20:continue
        u=z[1]-np.array([np.interp(32,s,r) for r in z[1:].T]);u/=max(1e-7,np.linalg.norm(u))
        n=np.array([-u[1],u[0]])
        if abs((z[1:][s<=32]-z[1])@n).max()<=1.25 and edge@u/l<=.95106 and (abs(edge@n)>=.8 or edge@u<0):ends+=1
    return int(zig),ends
def smooth(p,left,right,w,h):
    q=p.astype(float)
    if len(p)<26 or np.array_equal(p[0],p[-1]):return q
    # Only smooth locally straight runs; taper toward junctions.
    def avg(z):return gaussian_filter1d(z,4,axis=0,mode='nearest')
    t=np.arange(len(q));v=avg(q);tv=avg(t.astype(float))
    slope=(avg(q*t[:,None])-v*tv[:,None])/(avg(t.astype(float)**2)-tv**2)[:,None]
    v+=slope*(t-tv)[:,None]
    j=q[np.minimum(t+12,len(q)-1)]-q[np.maximum(t-12,0)]
    j/=np.maximum(np.linalg.norm(j,axis=1,keepdims=True),.001)
    n=j[:,::-1]*[-1,1]
    shift=((v-q)*n).sum(1).clip(-1.25,1.25)
    keep=np.linalg.norm(j-np.roll(j,6,axis=0),axis=1)<.19
    keep[:6]=True
    delta=n*shift[:,None]*keep[:,None]
    for reverse,free in [(False,left),(True,right)]:
        a=q[::-1] if reverse else q;b=delta[::-1] if reverse else delta
        b[:9]*=np.linspace(0,1,9)[:,None]
        if not free:continue
        # Fit the tangent behind the cap. Do not extend the end along the wire.
        v=a[6:min(len(a),35)];c=v.mean(0);u=np.linalg.eigh((v-c).T@(v-c))[1][:,-1]
        normal=u[::-1]*[-1,1];errors=(v-c)@normal
        dist=(a[:12]-c)@normal
        if abs(errors).max()>1.3 or errors.std()>.56 or abs(dist).max()>3.2:continue
        if abs((a[0]-a[8])@u)<5:continue
        weight=np.linspace(1,0,12)[:,None]
        b[:12]=(1-weight)*b[:12]-weight*dist[:,None]*normal
    return np.clip(q+delta,[0,0],[w-1,h-1])
def warp(mask,pts,field):
    # Interpolate local transverse displacements near the affected mask boundaries.
    if not len(pts) or abs(field).max()<.45:return mask
    y,x=np.where(cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)))
    dist,k=cKDTree(pts).query(np.stack([x,y],1))
    d=field[k];good=(dist<=9)&(np.linalg.norm(d,axis=1)>.40)
    if not good.any():return mask
    x=x[good];y=y[good];d=d[good]
    vals=cv2.remap(mask.astype(np.float32),(x-d[:,0]).astype('f'),(y-d[:,1]).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel()
    m=mask.copy();m[y,x]=vals>=.5
    return m
def topology(m):
    return cv2.connectedComponents(m,connectivity=8)[0],cv2.connectedComponents(1-m,connectivity=4)[0]
def measure(parts):
    a=b=0
    for p,l,r in parts:
        if len(p)>=12:
            x,y=stats(p);a+=x;b+=y
    return a,b
def process(x):
    i=x['image_id'];mask=np.asarray(Image.open(x['mask_path']),dtype=np.uint8)
    assert set(np.unique(mask))<={0,1} and (not mask.any())==x['empty']
    h,w=mask.shape;parts,pts=chains(mask)
    old=measure(parts)
    moved=[];at=np.zeros(mask.shape,dtype=np.int32);at[pts[:,1],pts[:,0]]=np.arange(len(pts))
    field=np.zeros((len(pts),2));changed=0
    for p,l,r in parts:
        q=smooth(p,l,r,w,h)
        if abs(q-p).max()>.01:
            before=stats(p);after=stats(q)
            if any(a>b for a,b in zip(after,before)):q=p
        field[at[p[:,1],p[:,0]]]=q-p
        moved.append((q,l,r))
    vec=measure(moved)
    new=warp(mask,pts,field);reason='unchanged';post=old
    if not np.array_equal(new,mask):
        reason='no_gain'
        if topology(mask)!=topology(new):reason='topology'
        elif abs(int(new.sum())-int(mask.sum()))>.025*mask.sum():reason='area'
        else:
            other,op=chains(new);metrics=measure(other)
            if metrics!=old and all(a<=b for a,b in zip(metrics,old)) and len(other)<=len(parts):
                if max(cKDTree(op).query(pts)[0].max(),cKDTree(pts).query(op)[0].max())<=3.2:
                    reason='accepted';post=metrics
        if reason!='accepted':new=mask
    folder=out/'train_candidates'
    path=folder/'masks'/f'{i}.png'
    if reason=='accepted':Image.fromarray(new).save(path)
    else:shutil.copyfile(x['mask_path'],path)
    # The vector paths are an alternative to re-skeletonizing PNGs; no instance identity inferred.
    serial=[dict(xy=q.round(3).tolist(),start_free=l,end_free=r) for q,l,r in moved]
    vp=folder/'centerlines'/f'{i}.json'
    vp.write_text(json.dumps(dict(image_id=i,width=w,height=h,split='train',source_sha256=x['mask_sha256'],status='auto_suggested',paths=serial),separators=(',',':')),encoding='utf8')
    assert np.array_equal(np.array(Image.open(path)),new)
    return dict(image=i,source=x['mask_path'],source_sha=x['mask_sha256'],output_sha=sha(path),choice=x['reviewed'] or 'A',pending=int(x['mask_conflict'] and not x['reviewed']),empty=int(x['empty']),reason=reason,changed_px=np.count_nonzero(mask!=new),zig0=old[0],end0=old[1],zig_png=post[0],end_png=post[1],zig_vec=vec[0],end_vec=vec[1],paths=len(parts),max_move=round(float(np.max(np.linalg.norm(field,axis=1),initial=0)),3))
if __name__=='__main__':
    pool=read(out/'pool.json')
    assert len(pool)==1492 and {x['image_id'] for x in pool}==ids(voc/'ImageSets/Segmentation/train.txt')
    for x in pool:assert sha(Path(x['mask_path']))==x['mask_sha256']
    with zipfile.ZipFile(out/'backup.zip') as z:assert z.testzip() is None
    for k in ['masks','centerlines']:
        path=out/'train_candidates'/k
        path.mkdir(parents=True,exist_ok=True)
        assert not any(path.iterdir())
    rows=[]
    with ProcessPoolExecutor(6) as ex:
        for n,row in enumerate(ex.map(process,pool,chunksize=4)):
            rows.append(row)
            if (n+1)%200==0:print(n+1,Counter(r['reason'] for r in rows))
    write(out/'mask1492.csv',rows)
    print(Counter(r['reason'] for r in rows),{k:sum(r[k] for r in rows) for k in ['zig0','end0','zig_png','end_png','zig_vec','end_vec']})
    assert all(sha(root/k)==v for k,v in read(out/'sources.json').items())
    print('verified')

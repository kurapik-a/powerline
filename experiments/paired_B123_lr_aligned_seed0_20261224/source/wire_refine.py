from wire_clean import *
from scipy.ndimage import map_coordinates
from functools import lru_cache
folder=out/'clean_train'
initial=out/'train_candidates'
@lru_cache
def reference():
    return {x['image']:x for x in csv.DictReader((out/'fine86.csv').open(encoding='utf-8-sig')) if x['split']=='train'}
def valid(a,b):
    # A changed region cannot add, remove or merge connected foreground/background components.
    for x,y,n in [(a,b,8),(1-a,1-b,4)]:
        u,l=cv2.connectedComponents(x,connectivity=n)
        v,r=cv2.connectedComponents(y,connectivity=n)
        if u!=v:return False
        common=(l>0)&(r>0)
        pair=np.unique(l[common].astype('int64')*v+r[common])
        if len(pair)!=u-1 or len(np.unique(pair//v))!=u-1 or len(np.unique(pair%v))!=u-1:return False
    return True
def patches(mask,pts,disp):
    hot=pts[np.linalg.norm(disp,axis=1)>.57]
    if not len(hot):return mask
    roi=np.zeros_like(mask);roi[hot[:,1],hot[:,0]]=1
    n,lab,bb,_=cv2.connectedComponentsWithStats(cv2.dilate(roi,np.ones((19,19),np.uint8)))
    result=mask.copy()
    tree=cKDTree(pts)
    for j,(x,y,w,h,_) in enumerate(bb[1:],1):
        yy,xx=np.nonzero(lab[y:y+h,x:x+w]==j);xx+=x;yy+=y
        dd,kk=tree.query(np.stack([xx,yy],1))
        shift=disp[kk]*np.clip((9-dd[:,None])/3,0,1)
        use=np.linalg.norm(shift,axis=1)>.38
        u=xx[use];v=yy[use];d=shift[use]
        if not len(d):continue
        s=np.s_[max(y-10,0):y+h+10,max(x-10,0):x+w+10]
        was=result[s].copy()
        result[v,u]=(map_coordinates(mask,[v-d[:,1],u-d[:,0]],order=1,mode='nearest',output=float)>=.5)
        if np.array_equal(was,result[s]):continue
        if not valid(was,result[s]):result[s]=was;continue
        before,pp=chains(was);after,qq=chains(result[s])
        if len(after)>len(before) or not len(qq) or max(cKDTree(qq).query(pp)[0].max(initial=0),cKDTree(pp).query(qq)[0].max(initial=0))>3.25:
            result[s]=was;continue
        a=measure(before);b=measure(after)
        if a==b or any(v>u for v,u in zip(b,a)):result[s]=was
    return result
def grade(t,points):
    dist=t.query(points)[0]
    return [int((dist<=2).sum()),int((dist<=4).sum()),float(dist.clip(0,8).sum()),len(points)]
def one(x):
    i=x['image_id'];p=Path(x['mask_path']);a=np.array(Image.open(p),np.uint8)
    parts,pts=chains(a);old=measure(parts)
    vecfile=initial/'centerlines'/(i+'.json')
    paths=read(vecfile)['paths'];assert len(paths)==len(parts)
    vec=[np.array(y['xy']) for y in paths]
    move=np.zeros((len(pts),2))
    index=np.zeros(a.shape,'i');index[pts[:,1],pts[:,0]]=np.arange(len(pts))
    for (q,l,r),v in zip(parts,vec):
        assert v.shape==q.shape
        move[index[q[:,1],q[:,0]]]=v-q
    sm=measure([(v,0,0) for v in vec])
    ref=None
    if i in reference():
        row=reference()[i];assert sha(root/row['path'])==row['sha']
        lines=[densify(np.array(f['polyline_xy'])) for ins in read(root/row['path'])['instances'] for f in ins['fragments']]
        if lines:ref=np.concatenate(lines)
    best=old;keep=a;chosen='same';outpts=pts
    if sum(old)>0:
        for source,b in [('local',patches(a,pts,move)),('global',np.array(Image.open(initial/'masks'/(i+'.png')),np.uint8))]:
            if np.array_equal(b,a) or abs(int(b.sum())-int(a.sum()))>.025*a.sum():continue
            m,z=chains(b);score=measure(m)
            if len(m)>len(parts) or sum(score)>=sum(best) or any(t>u for t,u in zip(score,old)):continue
            if not valid(a,b) or max(cKDTree(pts).query(z)[0].max(),cKDTree(z).query(pts)[0].max())>3.25:continue
            if ref is not None:
                h=cKDTree(ref)
                if grade(h,z)[2]/len(z)>grade(h,pts)[2]/len(pts)+.005:continue
                if grade(cKDTree(z),ref)[1]<grade(cKDTree(pts),ref)[1]:continue
            keep=b;best=score;chosen=source;outpts=z
    path=folder/'masks'/p.with_name(i+'.png').name
    if chosen=='same':shutil.copyfile(p,path)
    else:Image.fromarray(keep).save(path)
    assert np.array_equal(keep,np.array(Image.open(path)))
    check={}
    if ref is not None:
        h=cKDTree(ref)
        for label,z in [('raw',pts),('png',outpts),('vec',pts+move)]:
            for k,v in zip(['near2','near4','err','N'],grade(h,z)):check[label+'_'+k]=v
            for k,v in zip(['cov2','cov4','dist','M'],grade(cKDTree(z),ref)):check[label+'_'+k]=v
    delta=np.linalg.norm(move,axis=1)
    return dict(image=i,split='train',status='auto_suggested',input=str(p.relative_to(root)),sha=x['mask_sha256'],png_sha=sha(path),vector_sha=sha(vecfile),version=x['reviewed'] or 'A',pending=int(x['mask_conflict'] and not x['reviewed']),empty=int(x['empty']),method=chosen,px=int(np.count_nonzero(keep!=a)),zig0=old[0],end0=old[1],zig_png=best[0],end_png=best[1],zig_vec=sm[0],end_vec=sm[1],max_move=round(float(delta.max(initial=0)),3),vector_pixels_over_05=int((delta>.5).sum())),check
if __name__=='__main__':
    pool=read(out/'pool.json')
    assert len(pool)==1492 and {x['image_id'] for x in pool}==ids(voc/'ImageSets/Segmentation/train.txt')
    assert all(sha(root/k)==v for k,v in read(out/'sources.json').items())
    (folder/'masks').mkdir(parents=True,exist_ok=False)
    rows=[];cross=[]
    with ProcessPoolExecutor(6) as ex:
        for n,(row,ref) in enumerate(ex.map(one,pool,chunksize=3),1):
            rows.append(row)
            if ref:cross.append(dict(image=row['image'],**ref))
            if n%200==0:print(n,Counter(r['method'] for r in rows))
    write(out/'intermediate_manifest.csv',rows);write(out/'train_crosscheck.csv',cross)
    print(len(cross),Counter(r['method'] for r in rows),{k:sum(r[k] for r in rows) for k in ['zig0','end0','zig_png','end_png','zig_vec','end_vec','px']})
    for label in ['raw','png','vec']:
        s=lambda k:sum(r[label+'_'+k] for r in cross)
        print(label,s('near2')/s('N'),s('near4')/s('N'),s('err')/s('N'),s('cov2')/s('M'),s('cov4')/s('M'),s('dist')/s('M'))
    print('verified',all(sha(root/k)==v for k,v in read(out/'sources.json').items()))

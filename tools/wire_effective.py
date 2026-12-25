"""Measure coverage on identical subsets and check heat/valid maps at manual samples."""
from wire_diagnose import inputs,reference,load,dest,read,np,exp,cKDTree,write,out,root,rows,sha
from wire_targets import ContinuousWeakStore
from scipy.ndimage import map_coordinates

release,fine=inputs()
pool={x['image_id']:x for x in read(out/'pool.json')}
store=ContinuousWeakStore(dest)
records=[]
for r in release:
    i=r['image']
    if i not in fine:continue
    ref=reference(fine[i])
    if ref is None:continue
    _,_,old,v1=load(r)
    v2=[np.array(x['xy']) for x in read(dest/'centerlines'/(i+'.json'))['paths']]
    result=store.get(pool[i])
    valid0=np.load(exp/'fullmask_reviewed_v1/weak_targets'/(i+'_valid.npy'))
    valid=result['valid']
    assert (valid<=valid0).all() and (bool((valid!=valid0).any())==(i in store.ignore))
    x,y=np.rint(ref).astype(int).T
    x=x.clip(0,valid.shape[1]-1);y=y.clip(0,valid.shape[0]-1)
    keep=valid[y,x]>0
    report=dict(image=i,n=len(ref),kept=int(keep.sum()),base_kept=int(valid0[y,x].sum()),
                extra_ignore=int((valid!=valid0).sum()))
    for key,paths in [('raw',old),('v1',v1),('v2',v2)]:
        d=cKDTree(np.concatenate(paths)).query(ref)[0]
        for t in [2,4]:
            report[key+'_cov'+str(t)]=int(((d<=t)&keep).sum())
    for key,heat in [('raw',np.load(exp/'fullmask_reviewed_v1/weak_targets'/(i+'_heat.npy'))),('v2',result['heat'])]:
        h=map_coordinates(heat.astype(float),ref.T[::-1],order=1,mode='nearest')
        report[key+'_response']=float(h[keep].sum())
    records.append(report)
write(dest/'effective.csv',records)
print({k:sum(r[k] for r in records) for k in records[0] if k!='image'})
for data in [rows(dest/'release.csv'),rows(dest/'supervision.csv')]:
    assert len(data)==1492
    for r in data:
        i=r['image']
        if 'sha' in r:assert sha(root/r['input'])==r['sha']
        assert sha(dest/'centerlines'/(i+'.json'))==r['vector_sha']
print('source and vector hashes checked')

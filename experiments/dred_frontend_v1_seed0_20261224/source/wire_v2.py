"""Versioned train-only continuous supervision, with local reference protection."""
from wire_diagnose import (inputs,reference,load,verify,dest,root,read,out,sha,write,
                           segdist,np,cKDTree,stats,measure,json,Counter)
from wire_variants import metrics,report,allowed
from wire_select import policy
from wire_ridge import make
from scipy.ndimage import distance_transform_edt
from pathlib import Path
import sys

def protect(parts,old,proposed,ref):
    # Freeze original nearest nodes around every lost manual sample.
    # For projection losses, restore both endpoints of nearby original segments.
    a=np.concatenate(old)
    tree=cKDTree(a)
    d,k=tree.query(ref)
    s=segdist(old,ref)
    rt=cKDTree(ref)
    rev=rt.query(a)[0]
    blocked=np.zeros(len(a),bool)
    paths=proposed
    def lost(before,after):
        return ((before<=2)&(after>2))|((before<=4)&(after>4))
    for step in range(6):
        q=np.concatenate(paths)
        drop=lost(d,cKDTree(q).query(ref)[0])
        shift=lost(s,segdist(paths,ref))
        back=lost(rev,rt.query(q)[0])
        if not (drop.any() or shift.any() or back.any()):
            return paths,int(blocked.sum()),step
        blocked[k[drop]]=True
        blocked|=back
        if shift.any():
            # Original 8-neighbor segments have length <= sqrt(2).
            for nodes in tree.query_ball_point(ref[shift],s[shift]+1.415):
                blocked[nodes]=True
        pos=0
        paths=[]
        for p,z in zip(old,proposed):
            region=blocked[pos:pos+len(p)];pos+=len(p)
            if not region.any() or np.array_equal(z,p):
                paths.append(z);continue
            if step>=3:
                paths.append(p);continue
            t=np.clip((distance_transform_edt(~region)-2)/12,0,1)
            w=(t*t*(3-2*t))[:,None]
            trial=(p+w*(z-p)).round(3)
            paths.append(trial if allowed(p,trial) else p)
    return old,int(blocked.sum()),6

def check(old,paths,ref):
    raw=np.concatenate(old);q=np.concatenate(paths)
    d=cKDTree(raw).query(ref)[0];e=cKDTree(q).query(ref)[0]
    ds=segdist(old,ref);es=segdist(paths,ref)
    k=cKDTree(ref)
    rows={}
    for key,a,b in [('point',d,e),('segment',ds,es),('reverse',k.query(raw)[0],k.query(q)[0])]:
        for th in (2,4):
            drop=int(((a<=th)&(b>th)).sum())
            assert not drop,(key,th,drop)
            rows[f'{key}_lost{th}']=drop
            rows[f'{key}_gain{th}']=int(((a>th)&(b<=th)).sum())
    return rows

def process(r,f,write_output=False):
    i=r['image']
    doc,parts,old,first=load(r)
    ref=reference(f) if f else None
    z=policy(parts,old,make(doc,parts,old,[.5])[0])
    changes=iterations=0
    paths=z;records=[];pair=None
    if ref is not None:
        paths,changes,iterations=protect(parts,old,z,ref)
        for label,p in [('raw',old),('v1',first),('auto',z),('v2',paths)]:
            records.append(dict(image=i,method=label,**metrics(p,ref)))
        pair=dict(image=i,**check(old,paths,ref))
    for p,q,(_,l,h),item in zip(old,paths,parts,doc['paths']):
        assert np.isfinite(q).all() and (q>=0).all() and (q<=[doc['width']-1,doc['height']-1]).all()
        assert p.shape==q.shape and (l or np.array_equal(p[0],q[0])) and (h or np.array_equal(p[-1],q[-1]))
        assert item['start_free']==l and item['end_free']==h
        item['xy']=q.tolist()
    doc.update(version='continuous_v2',training_ready=False,status='auto_suggested',
               reference_sha256=f['sha'] if ref is not None else None)
    mv=np.linalg.norm(np.concatenate(paths)-np.concatenate(old),axis=1) if old else np.zeros(1)
    zig,end=measure([(p,0,0) for p in paths])
    assert zig<=int(r['zig0']) and end<=int(r['end0'])
    row=dict(image=i,split='train',status='auto_suggested',input=r['input'],sha=r['sha'],
             version=r['version'],pending=r['pending'],empty=r['empty'],reference=int(ref is not None),
             blocked=changes,steps=iterations,chains=len(paths),max_move=round(mv.max(),5),
             changed=int(mv.max()>0),over05=int((mv>.5).sum()),zig0=r['zig0'],end0=r['end0'],
             zig_v1=r['zig_vec'],end_v1=r['end_vec'],zig_v2=zig,end_v2=end)
    if write_output:
        path=dest/'centerlines'/(i+'.json')
        with path.open('x',encoding='utf8') as stream:
            json.dump(doc,stream,separators=(',',':'))
        row['vector_sha']=sha(path)
    return row,records,pair

def build(full):
    verify()
    release,fine=inputs()
    pool={x['image_id']:x for x in read(out/'pool.json')}
    assert len(pool)==1492
    if full:
        for r in release:
            x=pool[r['image']]
            assert sha(Path(x['image_path']))==x['image_sha256']
            assert sha(root/r['input'])==x['mask_sha256']==r['sha']
        (dest/'centerlines').mkdir()
    pairs=[];records=[];results=[]
    for r in release:
        f=fine.get(r['image'])
        if not full and not f:continue
        row,data,pair=process(r,f,full)
        results.append(row);records.extend(data)
        if pair:pairs.append(pair)
        if len(results)%250==0:print(len(results),flush=True)
    assert len(pairs)==63
    report(records)
    print(Counter(x['steps'] for x in results))
    print({k:sum(int(x[k]) for x in results) for k in ('changed','blocked','zig0','end0','zig_v1','end_v1','zig_v2','end_v2')})
    if full:
        verify()
        write(dest/'release.csv',results);write(dest/'comparison.csv',records);write(dest/'paired.csv',pairs)

if __name__=='__main__':
    build('--export' in sys.argv)

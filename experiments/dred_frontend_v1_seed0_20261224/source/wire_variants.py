"""Test unguarded shape constraints before using manual references."""
from wire_diagnose import (inputs,reference,load,terminal,stats,np,cKDTree,dest,write,measure,
                           verify,segdist)
from wire_clean import smooth
from scipy.ndimage import distance_transform_edt

def allowed(p,q):
    return len(p)<12 or all(x<=y for x,y in zip(stats(q),stats(p)))

def candidate(p,left,right,w,h):
    q=smooth(p,left,right,w,h).round(3)
    if not np.array_equal(q,p) and not allowed(p,q):return p
    return q

def strength(p,q,left,right):
    # Taper from free caps and significant kinks, using only skeleton geometry.
    n=len(p)
    pos=np.arange(n)
    d=np.minimum(pos if left else pos*0+n,n-1-pos if right else n)
    cap=np.clip((22-d)/10,0,1)
    m=np.linalg.norm(q-p,axis=1)
    hot=(m>.52)&(d>=12)
    local=np.clip((15-distance_transform_edt(~hot))/10,0,1) if np.any(hot) else np.zeros(n)
    return np.maximum(cap,local)[:,None]

def blend(p,q,alpha):
    r=(p+(q-p)*alpha).round(3)
    return r if allowed(p,r) else q

def variants(doc,parts,old):
    w,h=doc['width'],doc['height']
    names=['raw','full','half','local','local25','local50','cap']
    paths={s:[] for s in names}
    for p,(_,l,r) in zip(old,parts):
        q=candidate(p,l,r,w,h)
        if np.array_equal(p,q):
            for v in paths.values():v.append(p)
            continue
        s=strength(p,q,l,r)
        paths['raw'].append(p);paths['full'].append(q)
        idx=np.arange(len(p))
        cap=np.clip((22-np.minimum(idx if l else idx*0+len(p),len(p)-1-idx if r else len(p)))/10,0,1)[:,None]
        for name,alpha in [('half',.5+.5*cap),('local',s),('local25',.25+.75*s),('local50',.5+.5*s),('cap',cap)]:
            paths[name].append(blend(p,q,alpha))
    return paths

def rough(paths):
    # Mean magnitude of local second differences, sampled at original chain indices.
    z=np.concatenate([np.sqrt((np.diff(p,n=2,axis=0)**2).sum(1)) for p in paths if len(p)>=12])
    return z.sum(),len(z)

def metrics(paths,ref,seg=True):
    pts=np.unique(np.concatenate(paths),axis=0)
    d=cKDTree(pts).query(ref)[0]
    rev=cKDTree(ref).query(pts)[0]
    z,e=measure([(p,0,0) for p in paths])
    result=dict(n=len(d),c2=(d<=2).sum(),c4=(d<=4).sum(),err=d.clip(0,8).sum(),m=len(rev),
                near2=(rev<=2).sum(),near4=(rev<=4).sum(),rev_err=rev.clip(0,8).sum(),zig=z,end=e)
    result['rough'],result['nr']=rough(paths)
    if seg:
        s=segdist(paths,ref)
        result.update(seg2=(s<=2).sum(),seg4=(s<=4).sum(),seg_err=s.clip(0,8).sum())
    return result

def report(records):
    for mode in dict.fromkeys(r['method'] for r in records):
        sub=[r for r in records if r['method']==mode]
        total=lambda k:sum(r[k] for r in sub)
        base=[r for r in records if r['method']=='raw']
        print(mode,len(sub),{k:int(total(k)) for k in ['c2','c4','near2','near4','zig','end','seg2','seg4'] if k in sub[0]},
              'worse',sum(int(a['c2']<b['c2']) for a,b in zip(sub,base)),
              'err',round(total('err')/total('n'),6),'rough',round(total('rough')/total('nr'),6))

if __name__=='__main__':
    verify()
    release,fine=inputs()
    records=[]
    for r in release:
        i=r['image']
        if i not in fine:continue
        ref=reference(fine[i])
        if ref is None:continue
        doc,parts,old,first=load(r)
        for name,paths in {**variants(doc,parts,old),'v1':first}.items():
            records.append(dict(image=i,method=name,**metrics(paths,ref)))
    write(dest/'variants.csv',records)
    report(records)

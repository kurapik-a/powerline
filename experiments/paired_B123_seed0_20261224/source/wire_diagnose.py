"""Paired train-only analysis. Uses only the frozen V1 training references."""
import csv, json, zipfile, sqlite3
from collections import Counter
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from wire_audit import root,out,exp,voc,sha,read,ids,write,densify
from wire_clean import chains,measure,stats

v1=out/'clean_train'
dest=exp/'wire_continuous_20261220'

def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def inputs():
    release=rows(v1/'release.csv')
    train=ids(voc/'ImageSets/Segmentation/train.txt')
    assert len(release)==len(train)==1492 and {r['image'] for r in release}==train
    assert all(r['split']=='train' for r in release)
    fine={x['image']:x for x in rows(out/'fine86.csv') if x['split']=='train'}
    assert len(fine)==64 and fine.keys()<=train
    return release,fine

def reference(f):
    path=root/f['path']
    assert sha(path)==f['sha']
    doc=read(path)
    assert doc['image_id']==f['image'] and doc['split']=='train'
    manual=[densify(np.array(b['polyline_xy'])) for a in doc['instances'] for b in a['fragments']]
    return np.concatenate(manual) if manual else None

def load(r):
    i=r['image']
    src=root/r['input']
    vec=v1/'centerlines'/(i+'.json')
    assert sha(src)==r['sha'] and sha(vec)==r['vector_sha']
    doc=read(vec)
    assert doc['image_id']==i and doc['split']=='train' and doc['source_sha256']==r['sha']
    mask=np.array(Image.open(src))
    parts,_=chains(mask)
    old=[p.astype(float) for p,_,_ in parts]
    first=[np.array(p['xy'],float) for p in doc['paths']]
    assert [x.shape for x in old]==[x.shape for x in first]
    return doc,parts,old,first

def segdist(paths,points):
    # Exact projection. A segment outside this midpoint ball cannot beat
    # the nearest vertex, by the triangle inequality. Retain singletons.
    a=np.concatenate([p[:-1] if len(p)>1 else p for p in paths])
    b=np.concatenate([p[1:] if len(p)>1 else p for p in paths])
    delta=b-a
    length2=np.einsum('ij,ij->i',delta,delta)
    tree=cKDTree((a+b)*.5)
    upper=cKDTree(np.concatenate(paths)).query(points)[0]
    radius=upper+.5*np.sqrt(length2.max())+1.e-9
    result=upper**2
    for start in range(0,len(points),4096):
        sub=points[start:start+4096]
        groups=tree.query_ball_point(sub,radius[start:start+4096])
        j=np.concatenate(groups).astype(int)
        k=np.repeat(np.arange(len(sub)),list(map(len,groups)))
        diff=sub[k]-a[j]
        t=np.clip((diff*delta[j]).sum(1)/np.maximum(length2[j],1e-20),0,1)
        err=diff-t[:,None]*delta[j]
        np.minimum.at(result[start:],k,np.einsum('ij,ij->i',err,err))
    return np.sqrt(result)

def terminal(parts):
    return [((np.arange(len(p))<12)&left)|((np.arange(len(p))>=len(p)-12)&right) for p,left,right in parts]

def diagnose(r,ref):
    doc,parts,old,first=load(r)
    a=np.concatenate(old);b=np.concatenate(first)
    end=np.concatenate(terminal(parts))
    d,k=cKDTree(a).query(ref)
    e,h=cKDTree(b).query(ref)
    dseg=segdist(old,ref);eseg=segdist(first,ref)
    result=dict(image=r['image'],N=len(ref))
    def count(key,cond):result[key]=int(cond.sum())
    for name,x in [('raw',d),('v1',e),('raw_seg',dseg),('v1_seg',eseg),
                   ('body_only',cKDTree(np.where(end[:,None],a,b)).query(ref)[0]),
                   ('end_only',cKDTree(np.where(end[:,None],b,a)).query(ref)[0])]:
        for th in [2,4]:count(name+str(th),x<=th)
        result[name+'_sum']=float(x.clip(0,8).sum())
    for name,mask in [('lost',(d<=2)&(e>2)),('gained',(e<=2)&(d>2))]:
        count(name,mask)
        count(name+'_end',mask&(end[k]|end[h]))
        count(name+'_within025',mask&(abs(d-2)<=.25)&(abs(e-2)<=.25))
        count(name+'_within05',mask&(abs(d-2)<=.5)&(abs(e-2)<=.5))
        count(name+'_over1',mask&(abs(d-e)>1))
        count(name+'_exact',mask&(abs(d-2)<1e-9))
    count('lost_seg',(dseg<=2)&(eseg>2))
    count('gained_seg',(dseg>2)&(eseg<=2))
    count('lost_but_on_segment',(d<=2)&(e>2)&(eseg<=2))
    count('lost_over4',(d<=2)&(e>4))
    return result

def verify():
    assert sha(out/'clean_train_1492.zip')=='afddfa4019952309d1e54b52f1a9a2ab763a8fff85a0769a88ad7a21b82b65bb'
    with zipfile.ZipFile(out/'clean_train_1492.zip') as z:
        assert z.testzip() is None
    with sqlite3.connect((root/'review_records_v1/reviews.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        with sqlite3.connect((out/'before.sqlite3').as_uri()+'?mode=ro',uri=True) as before:
            for table in ['edits','journal']:
                sql=f"select k,body from {table} order by rowid"
                assert db.execute(sql).fetchall()==before.execute(sql).fetchall()

if __name__=='__main__':
    verify()
    release,fine=inputs()
    check={r['image']:r for r in rows(v1/'crosscheck.csv')}
    results=[]
    for r in release:
        i=r['image']
        if i not in fine:continue
        ref=reference(fine[i])
        if ref is None:continue
        row=diagnose(r,ref)
        assert all(row[n+str(t)]==int(check[i][s+'_cov'+str(t)]) for n,s in [('raw','raw'),('v1','vec')] for t in [2,4])
        results.append(row)
    assert len(results)==63
    dest.mkdir(exist_ok=True)
    write(dest/'diagnosis.csv',results)
    print({k:sum(x[k] for x in results) for k in results[0] if k!='image'})
    print(Counter(np.sign(x['v12']-x['raw2']) for x in results))

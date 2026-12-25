from pathlib import Path
import numpy as np, json, csv, hashlib, sqlite3, zipfile
from collections import Counter
from PIL import Image
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parents[1]
exp=root/'experiments'
m=exp/'m2_goldv1_20261025_v3'
r=root/'review_records_v1'
out=exp/'wire_clean_20261219'
voc=root/'transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,a):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8')
def ids(p):return set(p.read_text(encoding='utf-8-sig').split())
def densify(p,step=1):
    s=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    z=np.linspace(0,s[-1],int(np.ceil(s[-1]/step))+1)
    return np.stack([np.interp(z,s,v) for v in p.T],1)
def issues(p):
    v=np.diff(p,axis=0);L=np.linalg.norm(v,axis=1)
    a=np.degrees(np.arctan2(v[:-1,0]*v[1:,1]-v[:-1,1]*v[1:,0],(v[:-1]*v[1:]).sum(1)))
    zig=[i+1 for i in range(len(a)-1) if L[i+1]<=10 and min(abs(a[i]),abs(a[i+1]))>=18 and a[i]*a[i+1]<0]
    ends=[]
    for side,q in enumerate((p,p[::-1])):
        # Inspect a short terminal edge only if the previous run is nearly straight.
        if len(q)<3:continue
        edge=q[0]-q[1];length=np.linalg.norm(edge)
        if length>12 or length<.01:continue
        z=densify(q[1:])[:33]
        if len(z)<21:continue
        u=z[0]-z[-1];u=u/max(1e-8,np.linalg.norm(u));n=np.array([-u[1],u[0]])
        if np.max(abs((z-z[0])@n))>1.25:continue
        angle=np.degrees(np.arccos(np.clip(edge@u/length,-1,1)))
        if angle>=18 and (abs(edge@n)>=.8 or angle>=90):ends.append(side)
    return zig,ends,int((np.abs(a)>110).sum()),int((L<.25).sum())
def main():
    out.mkdir(exist_ok=False)
    c=sqlite3.connect((r/'reviews.sqlite3').as_uri()+'?mode=ro',uri=True)
    dest=sqlite3.connect(out/'before.sqlite3');c.backup(dest);c.close()
    def latest(t):return {k[5:]:json.loads(b) for k,b in dest.execute(f'select k,body from {t} order by rowid') if k.startswith('fine-')}
    edits=latest('edits');records=latest('journal')
    assert not dest.execute("select count(*) from edits where k like 'mask-%'").fetchone()[0]
    train=ids(voc/'ImageSets/Segmentation/train.txt');val=ids(voc/'ImageSets/Segmentation/val.txt')
    pool=read(exp/'fullmask_reviewed_v1/manifest.json')['pool']
    assert len(pool)==len(train)==1492 and {x['image_id'] for x in pool}==train and not train&val
    checks=read(m/'artifact_sha256.json')
    files={};docs=[];flags=[];changes=[];dups=[]
    for split,N in [('train',64),('val',22)]:
        group=ids(m/(split+'.txt'));assert len(group)==N and group<=(train if split=='train' else val)
        for i in sorted(group):
            src=m/'labels_train_val'/(i+'.json')
            assert sha(src)==checks['labels_train_val/'+src.name]
            info=edits.get(i);rec=records.get(i,{})
            p=r/info['file'] if info else src
            if info:assert info['id']==rec['labelVersion'] and info['source_sha256']==sha(src)
            d=read(p);assert i==d['image_id'] and split==d['split']
            rgb=voc/'JPEGImages'/(i+'.jpg')
            assert Image.open(rgb).size==(d['width'],d['height'])
            for f in [src,p]:files[str(f.relative_to(root))]=sha(f)
            row=dict(image=i,split=split,status=rec.get('status','无判定'),edited=int(bool(info)),path=str(p.relative_to(root)),sha=sha(p))
            for stage,doc in [('old',read(src)),('latest',d)]:
                lines={};counts=Counter();seen=set()
                for ins in doc['instances']:
                    lid=ins['instance_id'];assert lid not in seen and ins['fragments'];seen.add(lid)
                    for f in ins['fragments']:
                        q=np.array(f['polyline_xy'],float)
                        assert len(q)>1 and np.isfinite(q).all() and (q>=0).all() and (q<[d['width'],d['height']]).all()
                        key=(lid,f['fragment_id']);assert key not in lines
                        lines[key]=q
                        zig,ends,sharp,tiny=issues(q)
                        counts.update(zig=len(zig),ends=len(ends),sharp=sharp,tiny=tiny)
                        if stage=='latest' and (zig or ends or sharp or tiny):
                            flags.append(dict(image=i,split=split,id=lid,fragment=key[1],zig=len(zig),ends=len(ends),sharp=sharp,tiny=tiny,zig_indices=str(zig),end_sides=str(ends)))
                for k,v in dict(instances=len(seen),fragments=len(lines),**counts).items():row[stage+'_'+k]=v
                if stage=='old':old=lines
            row['different']=int(old.keys()!=lines.keys() or any(not np.array_equal(q,old[k]) for k,q in lines.items()))
            if lines:
                dense={k:densify(v) for k,v in lines.items()}
                for k,q in dense.items():
                    if len(q)<25:continue
                    tree=cKDTree(q)
                    for l,y in dense.items():
                        if l<=k or len(y)<25:continue
                        if np.any(q.max(0)+1<y.min(0)) or np.any(y.max(0)+1<q.min(0)):continue
                        overlap=(tree.query(y)[0]<=1).sum()/min(len(q),len(y))
                        if overlap>=.85:dups.append(dict(image=i,split=split,a=str(k),b=str(l),overlap=round(overlap,3)))
            docs.append(row)
    assert len(docs)==86
    print('fine',len(edits),len(flags),len(dups))
    for split in ['train','val']:
        print(split,{k:sum(a.get(k,0) for a in docs if a['split']==split) for k in docs[0] if k.startswith(('old_','latest_')) or k in ['edited','different']})
    write(out/'fine86.csv',docs)
    if flags:write(out/'fine_flags.csv',flags)
    if dups:write(out/'fine_overlaps.csv',dups)
    print('flags',sorted(flags,key=lambda a:-a['zig'])[:3])
    for x in pool:
        p=Path(x['mask_path']);i=x['image_id']
        assert p.is_relative_to(voc/'SegmentationClass') or p.is_relative_to(voc.parents[1]/'annotation_conflicts'/i)
        assert sha(p)==x['mask_sha256'] and sha(Path(x['image_path']))==x['image_sha256']
        files[str(p.relative_to(root))]=sha(p)
    dump(out/'sources.json',files);dump(out/'pool.json',pool)
    with zipfile.ZipFile(out/'backup.zip','x',zipfile.ZIP_DEFLATED) as z:
        for k in files:z.write(root/k,k)
        for name in ['before.sqlite3','sources.json','pool.json','fine86.csv']:z.write(out/name,name)
    with zipfile.ZipFile(out/'backup.zip') as z:assert z.testzip() is None
    print('backup verified',len(files))
if __name__=='__main__':main()

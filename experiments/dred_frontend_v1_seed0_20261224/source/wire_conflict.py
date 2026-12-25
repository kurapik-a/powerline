"""Screen for two distinct nearby human wires served by the same skeleton chain."""
from wire_diagnose import (inputs,read,root,load,densify,np,reference,dest,write,cKDTree,rows,sha)
import cv2
from itertools import combinations

def screen(r,f):
    doc,parts,old,first=load(r)
    a=np.concatenate(old);v=np.concatenate(first)
    q=np.concatenate([np.array(x['xy']) for x in read(dest/'centerlines'/(r['image']+'.json'))['paths']])
    t=cKDTree(a)
    which=np.repeat(np.arange(len(parts)),list(map(len,old)))
    lines=[]
    for ins in read(root/f['path'])['instances']:
        for b in ins['fragments']:
            p=densify(np.array(b['polyline_xy']))
            if len(p)<2:continue
            u=np.gradient(p,axis=0)
            u/=np.maximum(1e-8,np.linalg.norm(u,axis=1,keepdims=True))
            d,k=t.query(p)
            lines.append((ins['instance_id'],b['fragment_id'],p,u,k,d))
    hits=[]
    conflict=np.zeros(len(a),bool)
    for (i,g,p,u,k,d),(j,h,b,w,m,e) in combinations(lines,2):
        if i==j or min(len(p),len(b))<20:continue
        if np.any((p.max(0)+6<b.min(0))|(p.min(0)-6>b.max(0))):continue
        gap,z=cKDTree(b).query(p)
        ok=(gap>=1.5)&(gap<=6)&(abs((u*w[z]).sum(1))>.965)
        ok&=(which[k]==which[m[z]])&(np.linalg.norm(a[k]-a[m[z]],axis=1)<=2)&(d<=4)&(e[z]<=4)
        ix=np.flatnonzero(ok)
        if len(ix)<20:continue
        for run in np.split(ix,np.where((np.diff(ix)>3)|(np.diff(which[k[ix]])!=0))[0]+1):
            if len(run)<20:continue
            sample=run[len(run)//2]
            hits.append(dict(image=r['image'],id1=i,id2=j,frag1=g,frag2=h,chain=int(which[k[sample]]),
                       samples=len(run),median_gap=round(float(np.median(gap[run])),3),
                       x=round(float(p[sample,0]),2),y=round(float(p[sample,1]),2)))
            conflict[k[run]]=True;conflict[m[z[run]]]=True
    ref=reference(f)
    d,k=t.query(ref);e=cKDTree(v).query(ref)[0];s=cKDTree(q).query(ref)[0]
    risk=conflict[k]
    report=dict(image=r['image'],runs=len(hits),flagged=int(risk.sum()),total=len(ref))
    for mode,arr in [('v1',e),('v2',s)]:
        for name,miss in [('lost',(d<=2)&(arr>2)),('gained',(d>2)&(arr<=2))]:
            report[mode+'_'+name]=int(miss.sum())
            report[mode+'_'+name+'_flagged']=int((miss&risk).sum())
    if hits:
        ignore=np.zeros((doc['height'],doc['width']),np.uint8)
        xx,yy=a[conflict].astype(int).T
        ignore[yy,xx]=1
        ignore=cv2.dilate(ignore,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
        path=dest/'ignore_shared'/(r['image']+'.png')
        from PIL import Image
        Image.fromarray(ignore).save(path)
        report['ignore_sha']=sha(path)
        report['pixels']=int(ignore.sum())
    else:
        report.update(ignore_sha='',pixels=0)
    return hits,report

if __name__=='__main__':
    release,fine=inputs()
    (dest/'ignore_shared').mkdir(exist_ok=True)
    hits=[];report=[]
    for r in release:
        i=r['image']
        if i not in fine or int(fine[i]['latest_instances'])==0:continue
        h,b=screen(r,fine[i]);hits.extend(h);report.append(b)
    write(dest/'shared_chain.csv',sorted(hits,key=lambda x:-x['samples']))
    write(dest/'shared_summary.csv',report)
    print(len(hits),sum(x['runs']>0 for x in report),{k:sum(x[k] for x in report) for k in report[0] if k not in ('image','ignore_sha')})
    print(sorted(hits,key=lambda x:-x['samples'])[:4])
    print([x for x in report if x['image'].startswith('521_')])

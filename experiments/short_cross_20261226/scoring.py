from guard import *
from metrics import distances
from detection_metrics import score_image
def crossings(doc):
    # Proper intersections of visible GT segments of different instances for diagnostics only.
    paths=[(i,np.asarray(f['polyline_xy'])) for i,ins in enumerate(doc['instances']) for f in ins['fragments']]
    out=[]
    def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    for k,(i,p) in enumerate(paths):
        for j,q in paths[k+1:]:
            if i==j or np.any(p.max(0)<q.min(0)) or np.any(q.max(0)<p.min(0)):continue
            # prune overlapping segment boxes
            low=np.minimum(q[:-1],q[1:]);high=np.maximum(q[:-1],q[1:])
            for a,b in zip(p,p[1:]):
                ix=np.where(((high>=np.minimum(a,b))&(low<=np.maximum(a,b))).all(1))[0]
                if not len(ix):continue
                u=b-a;v=q[ix+1]-q[ix];w=q[ix]-a
                det=cross(u,v)
                good=np.abs(det)>1e-8
                t=cross(w,v)/np.where(good,det,1)
                s=cross(w,u)/np.where(good,det,1)
                for m in t[good&(t>=0)&(t<=1)&(s>=0)&(s<=1)]:out.append(a+u*m)
    return cKDTree(out) if out else None

def zones(ps,ds,stats,owners,tree):
    out={}
    for (a,b),z in stats.items():
        m=(ds[a]['pos']+ds[b]['pos'])/2
        i,j=owners[a//2],owners[b//2]
        out[a,b]=dict(zone=z['zone'],intersection=tree is not None and tree.query(m)[0]<=12,
                      label='unknown' if min(i,j)<0 else 'cross' if i!=j else 'same')
    return out

def score(doc,cuts,ps,pi,sel,slots,owners,reg,seed):
    r,hits,edges=measure(slots,[dict(a=a,b=b) for a,b in sel],owners)
    dr=score_image(pi,old.docs_to_truth(doc),width=doc['width'],height=doc['height'])
    r.update({f'{lev}{t}_{field}':dr['detection'][str(t)][lev][field] for lev in ['instance','fragment'] for t in [2,4,8] for field in ['tp','pred','gt']})
    r.update(abs_count=abs(len(pi)-len(doc['instances'])),complete=0,gap=0,ep_hit=0,empty_fp=len(pi) if not doc['instances'] else 0)
    if reg=='val' and doc['instances'] and '032001' not in doc['image_id']:
        im,fr,ep=old.evaluate_integrity_single(doc,old.flatten_paths(pi),seed)
        r.update(complete=int(im['complete']),gap=sum(int(z['gap']>=8) for z in fr),ep_hit=int((np.asarray(ep)<=4).sum()))
    r.update(curved=0,dual=0,direct=0)
    for c,pair in zip(cuts,slots):
        gt=np.array(c['hidden_gt'])
        if distances(gt[[len(gt)//2]],gt[[0,-1]])[0]>=.8:
            r['curved']+=1
            r['dual']+=int(min(pair)>=0)
            r['direct']+=int(tuple(sorted(pair)) in hits)
    return r

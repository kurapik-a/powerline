"""M4A, independent of the association arm. All indices refer to pre-link paths."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def distances(points,line):
    p=np.asarray(points,float)
    a=np.asarray(line,float)
    v=np.diff(a,axis=0)
    u=p[:,None,:]-a[None,:-1,:]
    t=np.clip((u*v).sum(2)/np.maximum((v*v).sum(1),1e-15),0,1)
    return np.linalg.norm(u-t[:,:,None]*v,axis=2).min(1)

def assign(cuts,paths,sample):
    # Normalize cut direction across the bundle before one-to-one matching.
    axes=[np.subtract(c['right_end'],c['left_end']) for c in cuts]
    trees=[cKDTree(sample(p,1.)[0]) for p in paths]
    slots=np.full((len(cuts),2),-1,int)
    for side in (0,1):
        score=np.zeros((len(cuts),len(paths)))
        tips={}
        for i,c in enumerate(cuts):
            right=side ^ int(axes[i]@axes[0]<0)
            stub=np.asarray(c['right_stub' if right else 'left_stub'])
            for j,tr in enumerate(trees):
                d=tr.query(stub)[0]
                cov=(d<=4.).mean()
                if cov>=.4:
                    score[i,j]=len(cuts)+1+cov-.05*np.minimum(d,4).mean()
                    # Scoring label only. Never passed into bridge construction.
                    tips[i,j]=2*j+int(np.argmin(np.linalg.norm(np.asarray(paths[j])[[0,-1]]-stub[0 if right else -1],axis=1)))
        for i,j in zip(*linear_sum_assignment(-score)):
            if score[i,j]:slots[i,side]=tips[i,j]
    ids,n=np.unique(slots[slots>=0],return_counts=True)
    for k in ids[n>1]:
        if len(set(np.where(slots==k)[0]))>1:slots[slots==k]=-1
    return slots

def measure(slots,links,owners):
    # Primary universe: selected edges between distinct matched stub endpoints.
    graph=[[],[]]
    selected=set()
    wrong=unknown=0
    for r in links:
        a,b=int(r['a']),int(r['b'])
        graph[0].append(a//2)
        graph[1].append(b//2)
        selected.add(tuple(sorted((a,b))))
        i,j=owners[a//2],owners[b//2]
        if min(i,j)<0:unknown+=1
        elif i!=j:wrong+=1
    mat=csr_matrix((np.ones(len(links)),tuple(graph)),shape=(len(owners),)*2)
    _,comp=connected_components(mat,directed=False)
    expected=set()
    both=same=recovered=0
    nodes=set()
    for a,b in slots:
        if min(a,b)<0:
            nodes.update(int(i) for i in (a,b) if i>=0)
            continue
        both+=1
        if a//2==b//2:same+=1
        else:
            nodes.update((a,b))
            expected.add(tuple(sorted((a,b))))
        recovered+=int(comp[a//2]==comp[b//2])
    pred={e for e in selected if set(e)<=nodes}
    hit=pred&expected
    return dict(cuts=len(slots),both=both,continuous=same,recovered=recovered,
                tp=len(hit),fp=len(pred-expected),fn=len(expected-hit),
                links=len(links),unknown=unknown,cross=wrong),hit,selected

def bridge_errors(g,paths,edge,cut):
    # Use the endpoints the solver actually chose, never optimize against hidden GT.
    da,db=[g.fit_endpoint_geometry(paths[e//2],e%2) for e in edge]
    br=g.compute_physcat_bridge_v3(da,db,n_samples=129)
    raw=g.build_adaptive_catenary_bridge(da,db,n_samples=129,t0_shrink=0.)['cat_pts']
    ends=np.stack([da['pos'],db['pos']])
    curves=dict(line=ends,bezier=br['bezier_pts'],quad=br['cat_pts'],raw=raw)
    gt=np.asarray(cut['hidden_gt'])
    sag=distances(gt[[len(gt)//2]],gt[[0,-1]])[0]
    row=dict(sag=float(sag),shrink=br['shrink_factor'],span=float(br['dist']))
    for name,curve in curves.items():
        assert np.allclose(curve[[0,-1]],ends,atol=1e-5)
        row[name]=float(distances(gt,curve).mean())
    return row

def ratios(r):
    def pct(n,d):return 100*n/d if d else None
    t,f,m=r['tp'],r['fp'],r['fn']
    return dict(precision=pct(t,t+f),recall=pct(t,t+m),edge_f1=pct(2*t,2*t+f+m),
                recovery=pct(r['recovered'],r['cuts']),conditional=pct(r['recovered'],r['both']),
                broken_rec=pct(r['recovered']-r['continuous'],r['both']-r['continuous']),
                cwsr=pct(r['cross'],r['links']-r['unknown']),unknown_pct=pct(r['unknown'],r['links']))

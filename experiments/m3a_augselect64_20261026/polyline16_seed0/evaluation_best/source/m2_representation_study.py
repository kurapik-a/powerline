"""Offline representation study. Never reads held-out test label geometry.

All distances refer to human polylines, not physical-wire ground truth accuracy.
Run with D:\\anaconda\\python.exe tools/m2_representation_study.py --gold ... --out ...
"""
from pathlib import Path
import argparse, json, csv, hashlib, sys, platform, time
import numpy as np
import scipy
from scipy.spatial import cKDTree


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def clean(p):
    p = np.asarray(p, float)
    return p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]]


def arc(p):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def interpolate(p, positions):
    s = arc(p)
    return np.column_stack([np.interp(positions, s, p[:, i]) for i in range(2)])


def resample(p, spacing=1., count=None, vertices=False):
    s = arc(p)
    q = np.linspace(0, s[-1], count or max(2, int(np.ceil(s[-1]/spacing))+1))
    if vertices:
        q = np.unique(np.r_[q, s])
    return interpolate(p, q)


def basis(t):
    return np.column_stack(((1-t)**3, 3*(1-t)**2*t, 3*(1-t)*t*t, t**3))


def fit_one(p):
    t = arc(p); t /= t[-1]
    a = basis(t)
    if len(p) < 4:
        cp = np.array([p[0], p[0]+(p[-1]-p[0])/3, p[0]+2*(p[-1]-p[0])/3, p[-1]])
    else:
        inner = np.linalg.lstsq(a[:, 1:3], p-a[:, :1]*p[0]-a[:, 3:4]*p[-1], rcond=None)[0]
        cp = np.vstack((p[0], inner, p[-1]))
    return cp, np.linalg.norm(a@cp-p, axis=1)


def fixed_bezier(p, k):
    s = arc(p); cuts = np.linspace(0, s[-1], k+1); cps=[]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        positions=np.unique(np.r_[np.linspace(lo,hi,max(6,int(np.ceil((hi-lo)/.75))+1)),s[(s>lo)&(s<hi)]])
        cps.append(fit_one(interpolate(p,positions))[0])
    return cps


def adaptive_bezier(p, tolerance):
    # Same endpoint-constrained chord-length LS as fixed K, greedy maximum-error split.
    # Includes original vertices; no smoothing and no global minimum-K claim.
    dense=resample(p, spacing=.75, vertices=True)
    pending=[dense]; result=[]
    while pending:
        q=pending.pop(); cp, error=fit_one(q)
        if error.max() > tolerance and len(q)>2:
            i=int(np.clip(np.argmax(error),1,len(q)-2))
            pending.extend([q[i:],q[:i+1]])
        else:
            result.append(cp)
    return result


def tessellate(cps, spacing=.5):
    out=[]
    for cp in cps:
        # ||B'(t)|| <= 3 max ||Pi+1-Pi||, so tessellation edges <= spacing.
        n=max(5,int(np.ceil(3*np.linalg.norm(np.diff(cp,axis=0),axis=1).max()/spacing))+1)
        q=basis(np.linspace(0,1,n))@cp
        out.append(q if not out else q[1:])
    return clean(np.vstack(out))


class PolylineDistance:
    """Exact query-point to tessellated segment distance with certified KD pruning."""
    def __init__(self,p):
        # Subdivision changes no polyline geometry and tightens the search radius.
        p=resample(clean(p),spacing=1.,vertices=True)
        self.a=p[:-1]; self.v=np.diff(p,axis=0)
        self.l2=np.sum(self.v*self.v,axis=1)
        self.mid=self.a+.5*self.v
        self.halfmax=float(np.sqrt(self.l2).max()/2)
        self.tree=cKDTree(self.mid)

    def candidates(self,q,ix):
        a=self.a[ix]; v=self.v[ix]
        t=np.clip(np.sum((q[:,None,:]-a)*v,axis=2)/np.maximum(self.l2[ix],1e-20),0,1)
        return np.linalg.norm(q[:,None,:]-a-t[:,:,None]*v,axis=2).min(axis=1)

    def __call__(self,q):
        k=min(9,len(self.a)); dist,ix=self.tree.query(q,k=k)
        if k==1:ix=ix[:,None];dist=dist[:,None]
        best=self.candidates(q,ix)
        # Any excluded segment is at least next-midpoint distance minus max half length away.
        if k<len(self.a):
            check=np.flatnonzero(dist[:,-1]-self.halfmax<best-1e-10)
            for j in check:
                ids=np.array(self.tree.query_ball_point(q[j],best[j]+self.halfmax+1e-9))
                best[j]=self.candidates(q[j:j+1],ids[None,:])[0]
        return best


def metrics(reference,pred,spacing=1.,refdist=None):
    q=resample(pred,spacing=spacing)
    r=resample(reference,spacing=spacing)
    rd=refdist or PolylineDistance(reference); pd=PolylineDistance(pred)
    x=rd(q)
    y=pd(r)
    # Uniform arc-length samples determine mean/percentile. Include all vertices
    # only for max, so dense cubic tessellation cannot bias average weighting.
    xmax=rd(pred).max(); ymax=pd(reference).max()
    # Mean is balanced by direction; percentile pools normalized arclength samples.
    return {'mean_px':float((x.mean()+y.mean())/2),
            'p95_px':float(np.percentile(np.r_[x,y],95)),
            'max_px':float(max(x.max(),y.max(),xmax,ymax)),
            'endpoint_px':float(max(np.linalg.norm(reference[0]-pred[0]),np.linalg.norm(reference[-1]-pred[-1])))}


def methods():
    return ([('polyline_'+str(n),'polyline',n) for n in [8,16,32,64]]+
            [('bezier_'+str(k),'fixed_bezier',k) for k in [1,2,4,8]]+
            [('adaptive_'+str(t),'adaptive',t) for t in [.0005,.001,.002,.004,.008]]+
            [('adaptive_2px','adaptive_px',2.),('adaptive_floor1','adaptive_floor',.002)])


def representation(p,kind,value,diagonal):
    if kind=='polyline':
        q=resample(p,count=value)
        return q,None,value,0
    tol=max(1.,value*diagonal) if kind=='adaptive_floor' else value*diagonal if kind=='adaptive' else value
    cps=fixed_bezier(p,value) if kind=='fixed_bezier' else adaptive_bezier(p,tol)
    return tessellate(cps),cps,3*len(cps)+1,len(cps)


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def self_test():
    p=np.array([[0.,0.],[100.,100.]])
    for _,kind,value in methods():
        q,cps,_,_=representation(p,kind,value,200)
        assert metrics(p,q)['max_px']<1e-8
        if cps:assert all(np.allclose(a[-1],b[0]) for a,b in zip(cps[:-1],cps[1:]))
    p=np.array([[0.,0.],[0.,10.],[10.,10.]])
    assert abs(PolylineDistance(p)(np.array([[4.,5.]]))[0]-4)<1e-10
    assert metrics(p,resample(p,count=2))['max_px']>6
    cps=adaptive_bezier(p,.1)
    assert metrics(p,tessellate(cps,.1),.1)['max_px']<.2
    # Compare accelerated distance to brute force on a random zigzag, including fallback.
    rng=np.random.default_rng(5);p=np.cumsum(rng.normal(size=(30,2)),axis=0)*20
    q=rng.normal(size=(50,2))*50
    a=p[:-1];v=np.diff(p,axis=0);t=np.clip(((q[:,None]-a)*v).sum(2)/(v*v).sum(1),0,1)
    exact=np.linalg.norm(q[:,None]-a-t[:,:,None]*v,axis=2).min(1)
    assert np.allclose(PolylineDistance(p)(q),exact,atol=1e-9)
    return {'straight_line_all_methods':'passed','C0_endpoints':'passed','corner':'passed','distance_vs_bruteforce':'passed'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gold',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();gold=Path(args.gold);out=Path(args.out)
    assert not out.exists(),'Use a new output directory'
    out.mkdir(parents=True)
    tests=self_test();start=time.time()
    manifest=json.loads((gold/'manifest.json').read_text(encoding='utf-8'))
    docs=[]
    for m in manifest:
        if m['split'] in ['train','val']:
            docs.append((m,json.loads((gold/m['label_file']).read_text(encoding='utf-8'))))
    config={'gold':str(gold),'methods':methods(),'fit_spacing_px':.75,'curve_tessellation_max_edge_px':.5,'evaluation_spacing_px':1.,
            'source_smoothing':'none','fixed_piece_boundaries':'equal source arclength','adaptive':'greedy max parameterized residual split; not globally minimal K',
            'metric':'bidirectional sample-to-polyline segment distances; max estimates refined in convergence check',
            'splits_used':['train','val'],'held_out_test_images':14,'seed':20261025,
            'tighter_tolerance_reason':'additional 0.0005/0.001 to assess dense adjacent wires; 2px editor reference',
            'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dump(out/'config.json',config);dump(out/'self_tests.json',tests)
    (out/'implementation_snapshot.py').write_bytes(Path(__file__).read_bytes())
    rows=[]; geometry={}; fragments={}; capacity=[]
    for di,(meta,d) in enumerate(docs):
        diag=float(np.hypot(d['width'],d['height']));allfrags=[(i['instance_id'],f) for i in d['instances'] for f in i['fragments']]
        capacity.append({'image_id':d['image_id'],'split':d['split'],'instances':len(d['instances']),
                         'max_fragments_per_instance':max([len(i['fragments']) for i in d['instances']] or [0])})
        dense_other={iid:np.vstack([resample(np.asarray(f['polyline_xy']),spacing=2.) for j,f in allfrags if j==iid]) for iid in {i for i,_ in allfrags}}
        for iid,f in allfrags:
            p=clean(f['polyline_xy'])
            # Canonical orientation independent of editor draw direction: increasing y, then x.
            if tuple(p[-1][::-1])<tuple(p[0][::-1]):p=p[::-1].copy()
            key=d['image_id']+'/'+f['fragment_id'];fragments[key]=(d,iid,f,p)
            other=[v for j,v in dense_other.items() if j!=iid]
            gap=float(np.percentile(cKDTree(np.vstack(other)).query(resample(p,spacing=2.))[0],5)) if other else None
            refdist=PolylineDistance(p)
            for name,kind,value in methods():
                q,cps,ncp,k=representation(p,kind,value,diag)
                err=metrics(p,q,refdist=refdist)
                tol=max(1.,value*diag) if kind=='adaptive_floor' else value*diag if kind=='adaptive' else value if kind=='adaptive_px' else 0.
                row={'image_id':d['image_id'],'sample_index':meta['sample_index'],'fragment_id':f['fragment_id'],'instance_id':iid,
                     'split':d['split'],'method':name,'length_px':float(arc(p)[-1]),'diagonal_px':diag,'K':k,
                     'control_points':ncp,'coordinate_scalars':2*ncp,'tolerance_px':tol,'neighbor_gap_p05_px':gap,
                     **err,'mean_diag':err['mean_px']/diag,'p95_diag':err['p95_px']/diag,'max_diag':err['max_px']/diag,
                     'within_tolerance':bool(err['max_px']<=tol+.05) if tol else '',
                     'max_over_quarter_neighbor_gap':bool(err['max_px']>gap/4) if gap is not None else ''}
                rows.append(row);geometry[(key,name)]={'control_points_xy':[c.tolist() for c in cps] if cps is not None else None,'polyline_xy':q.tolist() if cps is None else None}
        print(f'{di+1}/{len(docs)} {d["image_id"]}: {len(allfrags)} fragments',flush=True)
    write_csv(out/'per_fragment_metrics.csv',rows);write_csv(out/'image_capacity.csv',capacity)
    summaries=[]
    for split in ['train','val']:
        for name,_,_ in methods():
            rr=[r for r in rows if r['split']==split and r['method']==name]
            images={r['image_id'] for r in rr}
            summaries.append({'split':split,'method':name,'fragments':len(rr),'nonempty_images':len(images),
                'mean_coordinate_scalars':float(np.mean([r['coordinate_scalars'] for r in rr])),
                'mean_K':float(np.mean([r['K'] for r in rr])),'max_K':max(r['K'] for r in rr),
                'fragment_macro_mean_px':float(np.mean([r['mean_px'] for r in rr])),
                'image_macro_mean_px':float(np.mean([np.mean([r['mean_px'] for r in rr if r['image_id']==im]) for im in images])),
                'mean_fragment_p95_px':float(np.mean([r['p95_px'] for r in rr])),
                'p95_of_fragment_max_px':float(np.percentile([r['max_px'] for r in rr],95)),
                'worst_max_px':max(r['max_px'] for r in rr),
                'mean_max_diag':float(np.mean([r['max_diag'] for r in rr])),
                'mean_endpoint_px':float(np.mean([r['endpoint_px'] for r in rr])),
                'tolerance_pass_fraction':float(np.mean([r['within_tolerance'] for r in rr])) if rr[0]['tolerance_px'] else None,
                'quarter_neighbor_gap_exceed_fraction':float(np.mean([r['max_over_quarter_neighbor_gap'] for r in rr if r['max_over_quarter_neighbor_gap']!='']))})
    write_csv(out/'summary.csv',summaries);dump(out/'summary.json',summaries)
    # Numerical refinement on hardest validation fragments per method, never test.
    convergence=[]
    for name,kind,value in methods():
        hard=sorted([r for r in rows if r['split']=='val' and r['method']==name],key=lambda r:r['max_px'],reverse=True)[:5]
        for r in hard:
            key=r['image_id']+'/'+r['fragment_id'];_,_,_,p=fragments[key];g=geometry[(key,name)]
            q=tessellate([np.asarray(c) for c in g['control_points_xy']],.125) if g['control_points_xy'] is not None else np.asarray(g['polyline_xy'])
            e=metrics(p,q,spacing=.25)
            convergence.append({'image_id':r['image_id'],'fragment_id':r['fragment_id'],'method':name,'base_max_px':r['max_px'],
                'refined_max_px':e['max_px'],'max_delta_px':e['max_px']-r['max_px'],'mean_delta_px':e['mean_px']-r['mean_px']})
    write_csv(out/'sampling_convergence.csv',convergence)
    dump(out/'representations_train_val.json',geometry_to_json(geometry))
    dump(out/'run_status.json',{'complete':True,'images':len(docs),'fragments':len(fragments),'test_geometry_read':False,
                              'wall_seconds':time.time()-start,'max_absolute_sampling_delta_px':max(abs(r['max_delta_px']) for r in convergence)})
    print(json.dumps({'complete':True,'out':str(out),'seconds':time.time()-start}),flush=True)


def geometry_to_json(geometry):
    out={}
    for (key,name),g in geometry.items():out.setdefault(key,{})[name]=g
    return out


if __name__=='__main__':main()

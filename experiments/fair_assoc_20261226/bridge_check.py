"""A4 diagnostics, no changes to selected edges or tuning on validation."""
from prepare import D,g,load,old,np
from metrics import distances
import pandas as pd
def main():
    rows=[];all_cuts=[]
    for out in sorted(D.glob('???/scores.csv')):
        out=out.parent
        bundle,_=load(out/'train.pkl')
        b=pd.read_csv(out/'bridges.csv')
        b=b[b.arm=='A4']
        for file in sorted(out.glob('M4A*.pkl')):
            reg=file.name.split('_')[0]
            d,cuts,paths,_,_=load(file)
            iid=d['image_id']
            if out.name=='L40':
                for j,c in enumerate(cuts):
                    gt=np.array(c['hidden_gt'])
                    dev=distances(gt,gt[[0,-1]])
                    all_cuts.append(dict(reg=reg,image=iid,cut=j,mid=dev[len(gt)//2],peak=dev.max()))
            for r in b[(b.image==iid)&(b.reg==reg)].itertuples():
                a,z=[g.fit_endpoint_geometry(paths[e//2],e%2) for e in (r.a,r.b)]
                gt=np.array(cuts[r.cut]['hidden_gt'])
                br=g.compute_physcat_bridge_v3(a,z,129)
                line=np.stack([a['pos'],z['pos']])
                v=line[1]-line[0]
                t=(gt-line[0])@v/max(v@v,1e-10)
                inside=(t>=0)&(t<=1)
                cat=distances(gt,br['cat_pts'])
                assert np.isclose(cat.mean(),r.quad)
                sig=g.predict_epistemic_sigma90(br,bundle['conformal'],129)
                radius=np.interp(t,np.linspace(0,1,129),sig)
                curves=dict(line=line,quad=br['cat_pts'],bezier=br['bezier_pts'],
                            raw=g.build_adaptive_catenary_bridge(a,z,n_samples=129,t0_shrink=0.)['cat_pts'])
                rec=dict(front=r.front,seed=r.seed,reg=reg,image=iid,cut=r.cut,n=len(gt),inside=int(inside.sum()),
                         hits=int((cat<=radius).sum()),inside_hits=int(((cat<=radius)&inside).sum()),radius=radius.mean())
                for key,curve in curves.items():
                    dist=distances(gt,curve)
                    rec[key]=dist.mean()
                    rec['inside_'+key]=dist[inside].mean() if inside.any() else np.nan
                rows.append(rec)
    old.write_csv(D/'cut_curvature.csv',all_cuts)
    old.write_csv(D/'bridge_details.csv',rows)
    x=pd.DataFrame(rows)
    assert len(x.groupby(['front','seed','reg']))==18
    stats=[]
    for (f,s,r),u in x.groupby(['front','seed','reg']):
        rec=dict(front=f,seed=s,reg=r,n=len(u),points=u.n.sum(),inside=u.inside.sum(),
                 picp=100*u.hits.sum()/u.n.sum(),inside_picp=100*u.inside_hits.sum()/u.inside.sum(),radius=u.radius.mean())
        for k in ('line','quad','bezier','raw'):
            rec[k]=u[k].mean()
            rec['inside_'+k]=u['inside_'+k].mean()
        stats.append(rec)
    old.write_csv(D/'bridge_per_seed.csv',stats)
    print(pd.DataFrame(stats).groupby(['front','reg']).mean().round(3).to_string())
    print(pd.DataFrame(all_cuts).groupby('reg').mid.agg(['size','max']))
if __name__=='__main__':main()

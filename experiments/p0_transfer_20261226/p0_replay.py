from paired_eval import *
def original_cover(ps,d,tol):
    trees=[cKDTree(np.concatenate([sample_line(np.array(f['polyline_xy'],float),spacing=1.)[0] for f in ins['fragments']])) for ins in d['instances']]
    out=[]
    for p in ps:
        pts=sample_line(p,spacing=1.)[0]
        cov=[(tr.query(pts)[0]<=tol).mean() for tr in trees]
        out.append(int(np.argmax(cov)) if cov and max(cov)>=.70 else -1)
    return out
def replay():
 rows=[]
 for s in range(3):
    olddir=V/f'seed{s}'
    b=load(olddir/'bundle.pkl')
    for r in items:
        i=r['id']
        m,scale=load(O/f'cache/v2{s}/ext_{i}.pkl')
        rgb=np.array(Image.open(R/r['rgb_png']).convert('RGB'))
        d=read(R/r['annotation_file'])
        ps,n,base,sel,z,cache=build(m,scale,rgb,b) if scale>1 else official(m,rgb,b)
        del m
        orig=read(olddir/f'pred_ext/{i}_c2f.json')['C2F_A_scale']
        def key(x,y,v):return (*np.round(np.array([x,y],float).flatten(),2),bool(v))
        found={key(ps[a//2][-(a%2)],ps[c//2][-(c%2)],v):(a,c) for (a,c),v in sel.items()}
        assert len(orig['links'])==len(sel)==len(found),(s,i,len(orig['links']),len(found))
        for unit,t in [('eq',4*r['scale_vs_864']),('nat',4)]:
            cov=original_cover(ps,d,t);vote=ext_owners(ps,d,t)
            for x,y,v in orig['links']:
                e=found[key(x,y,v)]
                rows.append(dict(seed=s,id=i,unit=unit,u=e[0],v=e[1],visible=int(v),coverage=category(cov,e),vote=category(vote,e)))
    print(s,len(rows),flush=True)
 csvout(O/'old_edges_repaired.csv',rows)
if __name__=='__main__':replay()

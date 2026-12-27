from inputs import *
from paired import associate_paired
from safe import associate
from policy import assemble
from scipy.spatial import cKDTree
from unittest.mock import patch
import csv
def csvout(f,rows):
    with f.open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def ext_owners(paths,d,tol):
    # Nearest GT point votes within tolerance; aggregate visible fragments per wire.
    samples=[(i,sample_line(np.array(f['polyline_xy'],float),spacing=1.)[0]) for i,a in enumerate(d['instances']) for f in a['fragments']]
    if not samples:return [-1]*len(paths)
    tree=cKDTree(np.concatenate([p for i,p in samples]))
    labels=np.repeat([i for i,p in samples],[len(p) for i,p in samples])
    ids=[]
    for p in paths:
        q=sample_line(np.array(p,float),spacing=1.)[0]
        dist,j=tree.query(q)
        votes=np.bincount(labels[j[dist<=tol]],minlength=len(d['instances']))
        ids.append(int(votes.argmax()) if votes.max()>=.7*len(q) else -1)
    return ids
def category(owners,e):
    l,r=[owners[t//2] for t in e]
    return 'unknown' if min(l,r)<0 else 'same' if l==r else 'cross'
def build(m,scale,rgb,b,*,max_gap=None):
    max_gap=120*scale if max_gap is None else max_gap
    ps,_=trace_maps(m,.35,12*min(scale,2))
    cand=g.extract_physcat_v3_candidates(ps,m,max_gap=max_gap)
    with patch.object(g,'extract_physcat_v3_candidates',return_value=cand):
        _,info=g.solve_bv_physcat_v3(ps,m,b,max_gap=max_gap)
    base={(r['a'],r['b']):r['visible_bridge'] for r in info['links']}
    _,cap=associate(ps,cand,base,rgb,mode='combined',curve_limit=72*scale)
    weak,_=trace_maps(m,.18,5*min(scale,2))
    paths,sel,_=associate_paired(ps,cand,base,cap,rgb,weak,'anchored')
    es,vm,dd,xv,br,ds=cand
    scores=b['link_model'].predict_proba(vm,dd) if es else []
    z={}
    for k,e in enumerate(es):
        if e not in sel and e not in base:continue
        v,x=vm[k],xv[k]
        z[e]=dict(prob=scores[k],gap=dd[k],par=1-v[0],cos=1-v[1],lat=10*v[3],rms=v[6],step=v[7]*4,heat=x[1],align=x[7],lo=min(len(ps[j//2]) for j in e))
    return paths,len(ps),base,sel,z,{e:q for e,q in zip(es,br) if e in z}
def main(tag):
    src=O/'cache'/tag
    dest=O/'cache'/('edges_'+tag)
    dest.mkdir(exist_ok=True,parents=True)
    _,va=old.load_confirmed_docs()
    rows=[]
    for reg,i,rgb,d,cuts in cases(va):
        f=src/f'{reg}_{i}.pkl'
        out=dest/f.name
        if not out.exists():
            for wait in range(900):
                if f.exists():break
                time.sleep(1)
            m,scale=load(f)
            rec=build(m,scale,rgb,load(src/'fit.pkl'))
            del m
            save(out,rec)
        paths,n,base,sel,z,cache=load(out)
        own=ext_owners(paths,d,4.) if reg=='ext' else [r[0] for r in g._assign_paths_to_gt(paths,d)]
        for e,v in sel.items():
            if e in z:rows.append(dict(reg=reg,i=i,a=e[0],b=e[1],visible=int(v),base=int(e in base),label=category(own,e),**z[e]))
        if len(rows) and reg=='val':csvout(O/(tag+'_edges.csv'),rows)
    csvout(O/(tag+'_edges.csv'),rows)
    print(tag,'edges ready',flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:main(arg)

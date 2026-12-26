"""Post-link policies. Only predicted paths, candidate geometry and prior model outputs enter."""
import numpy as np
from scipy.spatial import cKDTree
from inspect_cases import geom,g,sample_line

def proposals(ds):
    if len(ds)<4:return {}
    result={}
    for a,b in sorted(cKDTree([q['pos'] for q in ds]).query_pairs(100.)):
        if a//2==b//2:continue
        d,c1,c2,par,h,k=geom(a,b,ds)
        if d<25 or min(c1,c2)<.4 or par<.30:continue
        # Allow small sign errors at a tangent nearly parallel to the chord.
        if min(h,k)>2 or max(h,k)<-2 or par>.95:continue
        p,q=ds[a]['pos'],ds[b]['pos']
        unit=(q-p)/d
        score=abs(h+k)/d+.18*(1-par)+.001*d
        result[a,b]=(p,q,unit,d,h-k,score)
    return result

def compatible(x,y):
    p,q,u,d,r,_=x
    a,b,v,l,t,_=y
    if u@v<0:a,b,v,t=b,a,-v,-t
    if u@v<.84 or r*t<=0 or min(d,l)<.55*max(d,l):return False
    w=(u+v)/np.linalg.norm(u+v)
    n=np.array([-w[1],w[0]])
    h=(p-a)@n;k=(q-b)@n
    return h*k>0 and min(abs(h),abs(k))>5 and max(abs(h),abs(k))<90 and max(abs((p-a)@w),abs((q-b)@w))<38

def propose_free(cand,base,mode,curves):
    edges,V,D,X,_,ds=cand
    used={i for e in base for i in e}
    proposals={}
    for edge,v,d,x in zip(edges,V,D,X):
        if used.intersection(edge):continue
        par,cos=1-v[0],1-v[1]
        tight=d<=10 and par>.85 and (d<=3 or cos>.8)
        extended=d<=25 and par>.93 and cos>.90 and v[3]*10<=3
        heat=x[1]>=.5 or x[5]>=.60
        if mode=='loose':ok=(tight or extended)
        elif mode=='short':ok=tight and (heat or v[6]<.6)
        elif mode=='evidence':ok=(tight and (heat or v[6]<.6)) or (extended and heat and v[6]<.85 and v[7]<.75)
        else:ok=False
        if ok:proposals[edge]=(d/25+v[3]+v[6]*.3+.25*(1-x[1]),True)
    if curves:
        open_curves={e:z for e,z in curves.items() if not used.intersection(e)}
        for e,x in open_curves.items():
            if x[5]>.58:continue
            if any(len({i//2 for i in (*e,*f)})==4 and y[5]<=.58 and compatible(x,y) for f,y in open_curves.items()):
                proposals[e]=(2+x[5],False)
    return proposals

def choose(base,options,n):
    parent=list(range(n))
    def root(a):
        while parent[a]!=a:a=parent[a]
        return a
    used=set()
    result={}
    def take(e,vis):
        a,b=e
        i,j=root(a//2),root(b//2)
        if a in used or b in used or i==j:return
        used.update(e)
        parent[i]=j
        result[e]=vis
    for e,vis in base.items():take(e,vis)
    assert len(result)==len(base)
    best={}
    for e,(value,vis) in sorted(options.items(),key=lambda z:z[1][0]):
        for tip in e:best.setdefault(tip,e)
        if all(best[tip]==e for tip in e):take(e,vis)
    return result

def assemble(paths,selected,cache):
    # Reproduce v3's visible polyline assembly. Identity-only edges never render.
    import networkx as nx
    graph=nx.Graph()
    graph.add_nodes_from(range(len(paths)))
    visible=graph.copy()
    links={}
    for (a,b),vis in selected.items():
        graph.add_edge(a//2,b//2)
        if vis:
            visible.add_edge(a//2,b//2)
            br=cache[a,b]
            bp=br['cat_pts'] if br['dist']<1 else sample_line(br['cat_pts'],1.)[0]
            links[a]=(b,bp);links[b]=(a,bp[::-1])
    assert not paths or nx.is_forest(graph)
    owner={i:k for k,c in enumerate(nx.connected_components(graph)) for i in c}
    groups={}
    for component in nx.connected_components(visible):
        tip=min(2*i+s for i in component for s in [0,1] if 2*i+s not in links)
        pts=[]
        while True:
            i,s=divmod(tip,2)
            q=np.asarray(paths[i],float)[::1-2*s]
            pts.extend(q[1:] if pts else q)
            other=2*i+1-s
            if other not in links:break
            tip,bp=links[other]
            pts.extend(bp[1:-1])
        groups.setdefault(owner[i],[]).append(np.asarray(pts))
    return list(groups.values())

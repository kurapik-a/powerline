"""Trace visible ridges, then match endpoints; identity links preserve unknown gaps."""
import numpy as np
import networkx as nx
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from local_data import sample_line


def length(p):return float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())


def trace_maps(maps,threshold=.35,min_length=12.):
    p=maps['heat'][0];d=maps['direction'];theta=.5*np.arctan2(d[1],d[0]);yy,xx=np.mgrid[:p.shape[0],:p.shape[1]]
    nx_,ny_=-np.sin(theta),np.cos(theta)
    plus=map_coordinates(p,[yy+ny_,xx+nx_],order=1,mode='nearest')
    minus=map_coordinates(p,[yy-ny_,xx-nx_],order=1,mode='nearest')
    ridge=(p>=threshold)&(p>=plus)&(p>=minus)
    sk=skeletonize(ridge);ys,xs=np.nonzero(sk);pixels=set(zip(xs.tolist(),ys.tolist()));adj={}
    for x,y in pixels:
        neighbors=[]
        for dy in [-1,0,1]:
            for dx in [-1,0,1]:
                q=(x+dx,y+dy)
                if (dx==dy==0) or q not in pixels:continue
                # Do not create triangular branch artifacts on staircase paths.
                if dx and dy and ((x+dx,y) in pixels or (x,y+dy) in pixels):continue
                neighbors.append(q)
        adj[(x,y)]=sorted(neighbors)
    visited=set();paths=[];short=0
    starts=sorted(k for k,v in adj.items() if len(v)!=2)
    def walk(a,b):
        result=[a];previous,current=a,b
        while True:
            visited.add(tuple(sorted([previous,current])));result.append(current)
            if len(adj[current])!=2:break
            nxt=adj[current][0] if adj[current][1]==previous else adj[current][1]
            if tuple(sorted([current,nxt])) in visited:break
            previous,current=current,nxt
        return result
    for a in starts+sorted(pixels):
        for b in adj[a]:
            if tuple(sorted([a,b])) in visited:continue
            q=np.asarray(walk(a,b),np.float32)
            if length(q)<min_length:short+=1;continue
            ix=q[:,0].astype(int);iy=q[:,1].astype(int)
            off=maps['offset'][:,iy,ix].T.clip(-1,1)*4
            q=q+off;q[:,0]=q[:,0].clip(0,p.shape[1]-1);q[:,1]=q[:,1].clip(0,p.shape[0]-1)
            paths.append(q)
    return paths,{'ridge_pixels':len(pixels),'paths_after_min_length':len(paths),'short_paths_removed':short}


def endpoint_description(path,maps,side):
    p=path if side==0 else path[::-1]
    sample,_=sample_line(p,spacing=1.)
    tangent=p[0]-sample[min(8,len(sample)-1)];tangent=tangent/max(np.linalg.norm(tangent),1e-6)
    q=sample[:min(12,len(sample))];x=q[:,0].clip(0,maps['heat'].shape[2]-1);y=q[:,1].clip(0,maps['heat'].shape[1]-1)
    embed=np.array([map_coordinates(v,[y,x],order=1,mode='nearest').mean() for v in maps['embedding']])
    return p[0],tangent,embed,length(path)


def candidate_edges(paths,maps,max_gap=80.):
    if len(paths)<2:return [],np.empty((0,21),np.float32)
    desc=[endpoint_description(path,maps,side) for path in paths for side in [0,1]]
    xy=np.stack([d[0] for d in desc]);edges=[];features=[]
    for a,b in sorted(cKDTree(xy).query_pairs(max_gap)):
        if a//2==b//2:continue
        pa,va,ea,la=desc[a];pb,vb,eb,lb=desc[b]
        delta=pb-pa;dist=float(np.linalg.norm(delta));unit=delta/max(dist,1e-6)
        ca,cb=float(va@unit),float(vb@(-unit));parallel=float(va@(-vb))
        if dist>2.5 and (ca<.7 or cb<.7):continue
        if parallel<.4:continue
        lat_a=abs(float(va[0]*delta[1]-va[1]*delta[0]));lat_b=abs(float(vb[0]*delta[1]-vb[1]*delta[0]))
        if max(lat_a,lat_b)>6+.1*dist:continue
        t=np.linspace(0,1,max(3,int(dist)+1));q=pa[None]+t[:,None]*delta[None]
        prob=map_coordinates(maps['heat'][0],[q[:,1],q[:,0]],order=1,mode='nearest')
        f=[dist/80,min(ca,cb),max(ca,cb),parallel,min(lat_a,lat_b)/8,max(lat_a,lat_b)/8,np.log1p(min(la,lb))/7,np.log1p(max(la,lb))/7,
           float(prob.mean()),float(np.quantile(prob,.1)),float((prob>=.35).mean()),
           float(np.linalg.norm(ea-eb)),float(ea@eb/(np.linalg.norm(ea)*np.linalg.norm(eb)+1e-6)),
           *np.abs(ea-eb).tolist()]
        assert len(f)==21
        edges.append((a,b));features.append(f)
    return edges,np.asarray(features,np.float32).reshape(-1,21)


def geometry_prob(features):
    if not len(features):return np.empty(0)
    score=2.5*features[:,3]-features[:,0]-.5*(features[:,4]+features[:,5])-1.
    # Tiny gaps are ordinary raster continuity, including an endpoint at a crossing.
    score=np.where(features[:,0]<2.5/80,2.*features[:,3],score)
    return 1/(1+np.exp(-score))


def connect_paths(paths,maps,relation=None,threshold=.5):
    edges,features=candidate_edges(paths,maps)
    probabilities=geometry_prob(features) if relation is None else relation.probability(features)
    graph=nx.Graph()
    for i,((a,b),p) in enumerate(zip(edges,probabilities)):
        if p>threshold:graph.add_edge(a,b,weight=float(p-threshold+1e-7),index=i)
    matching=nx.max_weight_matching(graph,maxcardinality=False,weight='weight')
    parent=list(range(len(paths)))
    def root(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    chosen=[];cycles=0
    for a,b in sorted(matching,key=lambda pair:-graph.edges[pair]['weight']):
        ia,ib=a//2,b//2
        if root(ia)==root(ib):cycles+=1;continue
        parent[root(ia)]=root(ib);i=graph.edges[a,b]['index']
        # Only fill an observed tiny/strongly supported raster gap. Other links are identity-only.
        visible=bool(features[i,0]*80<=2.5 or (features[i,0]*80<=20 and features[i,10]>=.9 and features[i,9]>=.35))
        chosen.append({'a':int(a),'b':int(b),'probability':float(probabilities[i]),'visible_bridge':visible})
    visible_graph=nx.Graph();visible_graph.add_nodes_from(range(len(paths)))
    links={}
    for edge in chosen:
        if edge['visible_bridge']:
            a,b=edge['a'],edge['b'];visible_graph.add_edge(a//2,b//2);links[a]=b;links[b]=a
    fragments=[];fragment_members=[]
    for component in nx.connected_components(visible_graph):
        ends=[2*i+s for i in sorted(component) for s in [0,1] if 2*i+s not in links]
        start=min(ends) if ends else 2*min(component);out=[];members=set();current=start
        while current//2 not in members:
            i,side=divmod(current,2);members.add(i);q=paths[i] if side==0 else paths[i][::-1]
            out.extend(q.tolist());exit_end=2*i+(1-side)
            if exit_end not in links:break
            current=links[exit_end]
        fragments.append(np.asarray(out,np.float64));fragment_members.append(members)
    groups={}
    for p,members in zip(fragments,fragment_members):groups.setdefault(root(next(iter(members))),[]).append(p)
    return list(groups.values()),{'candidate_edges':len(edges),'selected_edges':len(chosen),'cycle_edges_rejected':cycles,
                                 'identity_only_links':sum(not x['visible_bridge'] for x in chosen),'links':chosen}

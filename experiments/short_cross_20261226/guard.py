from features import *
from scipy.spatial import cKDTree
from policy import assemble
from local_graph import length
from scipy.ndimage import map_coordinates

def selected(folder):
    prior=json.loads((D/folder/'edges.json').read_text())
    import csv
    extra={}
    for r in csv.DictReader((N/'limit_edges.csv').open(encoding='utf-8-sig')):
        if r['arm']=='cap72' and r['front']+r['seed']==folder:
            extra.setdefault((r['reg'],r['image']),{})[int(r['a']),int(r['b'])]=r['visible']=='True'
    return {(r['reg'],r['image']):(r,extra.get((r['reg'],r['image']),{})) for r in prior if r['arm']=='A4'}
def rebuild(info,extra,bundle,cand):
    es,V,dd,X,br,ds=cand
    vis=bundle['vis_head'].predict_proba(X) if es else []
    visible={e:bool(d<=25 or p>=bundle['tau_vis']) for e,d,p in zip(es,dd,vis)}
    return {**{tuple(e):visible[tuple(e)] for e in info['edges']},**extra}
def support(paths,ds,edge):
    a,b=edge
    p,q=ds[a]['pos'],ds[b]['pos']
    t=ds[a]['t_out']-ds[b]['t_out']
    t=t/max(np.linalg.norm(t),1e-8)
    center=(p+q)/2
    closest=100.
    angle=0.
    for j,poly in enumerate(paths):
        if j in (a//2,b//2):continue
        diff=np.linalg.norm(poly-center,axis=1)
        z=int(np.argmin(diff))
        closest=min(closest,diff[z])
        if diff[z]>5:continue
        vec=poly[min(z+6,len(poly)-1)]-poly[max(0,z-6)]
        ang=np.degrees(np.arccos(np.clip(abs(t@vec)/max(np.linalg.norm(vec),1e-8),0.,1.)))
        angle=max(angle,ang)
    return float(closest),float(angle)

def edge_data(paths,cand,sel,extra):
    es,V,dd,X,br,ds=cand
    index={e:i for i,e in enumerate(es)}
    rows={}
    for e in sel:
        a,b=e
        d=np.linalg.norm(ds[a]['pos']-ds[b]['pos'])
        if d>25:continue
        i=index[e];v=V[i];x=X[i]
        near,angle=support(paths,ds,e)
        rows[e]=dict(d=d,near=near,angle=angle,zone='junction' if angle>=15 else 'close' if near<=5 else 'isolated',
                new=e in extra,par=1-v[0],cos=1-v[1],lat=v[3]*10,rms=v[6],step=v[7]*4,heat=x[1],align=x[7],
                lo=min(len(paths[a//2]),len(paths[b//2])),hi=max(len(paths[a//2]),len(paths[b//2])))
    return rows
if __name__=='__main__':
    allrows=[]
    for f in sorted(D.glob('???/train.pkl')):
        bun,_=load(f);group=f.parent.name
        for (reg,iid),(info,extra) in selected(group).items():
            _,_,ps,_,cand=load(f.parent/(reg+'_'+iid+'.pkl'))
            edges=rebuild(info,extra,bun,cand)
            own=info['owners']
            for (a,b),v in edge_data(ps,cand,edges,extra).items():
                i,j=own[a//2],own[b//2]
                allrows.append(dict(group=group,reg=reg,image=iid,a=a,b=b,label='unknown' if min(i,j)<0 else 'same' if i==j else 'cross',**v))
    old.write_csv(W/'diagnostic.csv',allrows)

import sys,json
from pathlib import Path
N=Path(__file__).resolve().parent
D=N.parent/'fair_assoc_20261226'
sys.path.insert(0,str(D))
from prepare import load,g,np,old
from metrics import assign,measure,ratios
from local_data import sample_line
def geom(a,b,ds):
    p,q=ds[a],ds[b]
    u=q['pos']-p['pos']
    d=np.linalg.norm(u)
    e=u/max(d,1e-7)
    v,w=p['t_out'],-q['t_out']
    return d,v@e,w@e,v@w,v[0]*u[1]-v[1]*u[0],w[0]*u[1]-w[1]*u[0]
if __name__=='__main__':
    print(g.MAX_GAP_DEFAULT)
    for f in sorted((D/'L40').glob('*_1854*.pkl')):
        doc,cuts,ps,leg,(edges,V,dist,X,br,ds)=load(f)
        bun,_=load(f.parent/'train.pkl')
        print(f.name[:16],len(ps))
        for i,(a,b) in enumerate(assign(cuts,ps,sample_line)):
            if min(a,b)<0: print(i,a,b);continue
            a,b=sorted((a,b))
            j=edges.index((a,b)) if (a,b) in edges else None
            print(i,a,b,np.round(ds[a]['pos']),np.round(ds[b]['pos']),np.round(geom(a,b,ds),2),len(ps[a//2]),len(ps[b//2]),'old',j,'p',round(bun['link_model'].predict_proba(V,dist)[j],3) if j!=None else '')
        if 'Spacer' in f.name:
            for i,p in enumerate(ps):
                if i>14:print(2*i,np.round(p[0]),np.round(p[-1]),len(p),np.round(ds[2*i]['t_out'],2),np.round(ds[2*i+1]['t_out'],2))
    print('train keys',_.keys())

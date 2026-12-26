from features import *
from scipy.spatial import cKDTree
from metrics import distances
from local_graph import length
def probe():
    for f in sorted(W.glob('???/M4A*_1854*.pkl')):
        d,cuts,ps,_,_=load(D/f.parent.name/f.name)
        heat,st,w1,w2=load(f)
        sets=[ps,st,w1,w2]
        m=[assign(cuts,p,sample_line) for p in sets]
        print(f.parent.name,f.name[:9],list(map(len,sets)))
        for i,c in enumerate(cuts):
            gt=np.array(c['hidden_gt'])
            if distances(gt[[len(gt)//2]],gt[[0,-1]])[0]<.8:continue
            for k in (0,1):
                if m[0][i,k]!=-1:continue
                stub=np.array(c['right_stub' if k else 'left_stub'])
                x,y=np.rint(stub).astype(int).T
                r=heat[y,x]
                print(i,k,'xy',stub[[0,-1]].round().astype(int).flatten(),'heat',np.round([r.max(),np.mean(r),np.mean(r>.18)],2),
                      'best',[(round(length(q[j[i,k]//2])) if j[i,k]!=-1 else None) for q,j in zip(sets,m)])
if __name__=='__main__':probe()

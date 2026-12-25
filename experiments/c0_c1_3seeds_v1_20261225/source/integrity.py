from local_data import *
from scipy.optimize import linear_sum_assignment
from collections import Counter
import csv
base=ROOT/'experiments/fullmask_reviewed_v1'
out=ROOT/'experiments/integrity_v1'
out.mkdir(exist_ok=True)
def write(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def pred(d,s):return read(base/f'seed{s}/full_mask/val/predictions'/(d['image_id']+'.json'))
def runs(a):
    z=np.flatnonzero(np.diff(np.r_[0,a,0]))
    return [(int(i),int(j)) for i,j in z.reshape(-1,2)]
def longest(a):return max([j-i for i,j in runs(a)]+[0])
def gt(d):return [(i,j,sample_line(f['polyline_xy'],1)[0]) for i,ins in enumerate(d['instances']) for j,f in enumerate(ins['fragments'])]
def evaluate(d,s):
    fs=gt(d);ps=[sample_line(p,1)[0] for p in pred(d,s)]
    G=cKDTree(np.concatenate([g for i,j,g in fs]))
    idx=np.repeat(np.arange(len(fs)),[len(g) for i,j,g in fs])
    owned=[[] for f in fs]; trees=[cKDTree(p) for p in ps]
    data=dict(seed=s,image=d['image_id'])
    ends=Counter(tuple(x) for p in ps for x in p[[0,-1]])
    branch=[]
    for k,p in enumerate(ps):
        dist,ii=G.query(p)
        votes=np.bincount(idx[ii[dist<=4]],minlength=len(fs));a=votes.argmax()
        if votes[a]>=.7*len(p):owned[a].append(k)
        for u in (p,p[::-1]):
            if G.query(u[0])[0]>4 or longest(G.query(u)[0]>4)<8 or G.query(u[-1])[0]<=4:continue
            for h,t in enumerate(trees):
                if h==k or len(ps[h])<len(p):continue
                r,b=t.query(u[0])
                if r<=4 and min(b,len(ps[h])-1-b)>=6 and G.query(ps[h][b])[0]<=4:
                    branch.append((k,h,*u[0],*u[-1]));break
    complete=set(range(len(d['instances'])))
    for a,(i,j,g) in enumerate(fs):
        ks=owned[a]
        D=np.array([trees[k].query(g)[0] for k in ks]+[np.full(len(g),np.inf)])
        ok=D<=4;union=ok.any(0)
        best=ok.mean(1).max()
        if best<.9:complete.discard(i)
        num=sum(((D.argmin(0)==k)&union).sum()>=12 for k in range(len(ks)))
        dup=longest(ok.sum(0)>=2)
        gap=max([v-u for u,v in runs(~union) if u>0 and v<len(g)]+[0])
        end=np.concatenate([ps[k][[0,-1]] for k in ks]) if ks else np.empty((0,2))
        cost=np.linalg.norm(g[[0,-1],None]-end[None],axis=2)
        err=['','']
        for e,b in zip(*linear_sum_assignment(cost)):
            err[e]=float(cost[e,b])
            endpoints.append(dict(**data,i=i,j=j,side=e,path=ks[b//2],x=g[-e,0],y=g[-e,1],px=end[b,0],py=end[b,1],error=err[e]))
        fragments.append(dict(**data,i=i,j=j,n=len(g),paths=' '.join(map(str,ks)),best=best,union=union.mean(),multi=num,gap=gap,duplicate=dup,start=err[0],end=err[1]))
    for k,h,x,y,u,v in branch:branches.append(dict(**data,path=k,main=h,x=x,y=y,ex=u,ey=v))
    images.append(dict(**data,instances=len(d['instances']),complete=len(complete),paths=len(ps),assigned=sum(map(len,owned)),junctions=sum(n>=3 for n in ends.values()),branches=len(branch)))
if __name__=='__main__':
    fragments=[];images=[];endpoints=[];branches=[];summary=[]
    for s in range(3):
        for d in load_documents()[0]['val']:
            if d['instances'] and '032001' not in d['image_id']:evaluate(d,s)
        f=[r for r in fragments if r['seed']==s];im=[r for r in images if r['seed']==s]
        e=np.array([r['error'] for r in endpoints if r['seed']==s])
        assert len(f)==227 and len(im)==19
        summary.append(dict(seed=s,**{k:sum(r[k] for r in im) for k in list(im[0])[2:]},whole=sum(r['best']>=.9 for r in f),multi=sum(r['multi']>=2 for r in f),gap=sum(r['gap']>=8 for r in f),dup=sum(r['duplicate']>=12 for r in f),hit=sum(e<=4),matched=len(e),median=np.median(e),p90=np.percentile(e,90)))
        print(summary[-1])
    for k in ['images','fragments','endpoints','branches','summary']:
        if globals()[k]:write(k,globals()[k])

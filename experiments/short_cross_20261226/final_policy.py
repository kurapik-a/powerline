from boundary import *

def rescue(ps,cand,base,cap,rgb,weak):
    ctx=anchors(ps,cand,base,rgb)
    if not ctx:return []
    lines=ridge(rgb,ctx)
    raw=candidates(ps,cand,base,cap,rgb,weak,lines,ctx)
    if not raw:return []
    rows,extra=raw
    accepted=[]
    for cost,a,b,z in rows:
        l,r,dev,tail,_=profile(rgb,z)
        if dev>10 or tail>18 or max(l,r)<20:continue
        if min(l,r)<10 and (a//2>=len(ps) or dev>3):continue
        if cost>1.10:continue
        accepted.append((cost+.01*dev,a,b,z))
    return sorted(accepted,key=lambda x:x[0]),extra

def decode(paths,cand,base,cap,rgb,weak):
    # base = selected A4 edges. cap includes frozen cap72 additions.
    stats=edge_data(paths,cand,cap,{e:v for e,v in cap.items() if e not in base})
    filtered=protect(cap,stats,'moderate')
    opt=rescue(paths,cand,base,cap,rgb,weak)
    ps,sel=attach(paths,filtered,opt,limit=1)
    return ps,sel,assemble(ps,sel,dict(zip(cand[0],cand[4])))

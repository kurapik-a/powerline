from side import *
from strategy import filter_edges

def protect(edges,stats,mode='selective'):
    # Veto only when two risk cues agree. No wholesale removal of crossing links.
    out={}
    for e,v in edges.items():
        if e in stats:
            z=stats[e]
            asym=z['lo']<25 and z['hi']>=4*z['lo']
            collision=z['d']<1 and z['par']<.8
            kink=z['lo']<25 and z['rms']>1.5 and z['align']<.7
            faint=z['heat']<.55 and (asym or z['step']>2)
            dense=z['near']<5 and asym and (z['par']<.99 or z['angle']>=8)
            if collision or kink or (mode!='tangent' and faint) or (mode=='selective' and dense):continue
        out[e]=v
    return out

def candidates(ps,cand,base,cap,rgb,weak,lines,ctx):
    if not ctx:return []
    extra=select_new(ps,weak,lines,ctx)
    ds=cand[-1]+[g.fit_endpoint_geometry(q,k) for q in extra for k in (0,1)]
    used={i for e in cap for i in e}
    n=len(ps)
    rows=[]
    for (a,b),z in proposals(ds).items():
        if b//2<n or a in used or b in used:continue
        p,q,u,d,r,score=z
        if d>85 or score>.68 or d<30:continue
        # Require the new gap to line up with an existing predicted occlusion.
        choices=[]
        for ref in ctx.values():
            if not compatible(z,ref):continue
            x,y=ref[:2] if ref[2]@u>0 else ref[1::-1]
            delta=max(np.linalg.norm(p-x),np.linalg.norm(q-y))
            if delta<55:choices.append(delta)
        if not choices:continue
        std,span,grad=texture(rgb,a,b,ds)
        if grad>=5 or std>25:continue
        cost=score+min(choices)/100+.10*(a//2>=n)+.04*grad
        rows.append((cost,a,b,z))
    return sorted(rows,key=lambda item:item[0]),extra

def attach(ps,sel,proposed,limit=2):
    if not proposed:return ps,sel
    rows,extra=proposed
    n=len(ps)
    used={i for e in sel for i in e}
    out=dict(sel);paths=list(ps)
    for cost,a,b,z in rows:
        if cost>1.10 or len(out)-len(sel)>=limit:break
        if a in used or b in used:continue
        tips=[]
        for i in (a,b):
            if i//2<n:tips.append(i)
            else:
                tips.append(2*len(paths)+i%2)
                paths.append(extra[i//2-n])
        out[tuple(tips)]=False
        used.update([a,b])
    return paths,out

def recovery(ps,cand,base,cap,rgb,weak):
    ctx=contexts(ps,cand,base,rgb)
    if not ctx:return {},{}
    lines=ridge(rgb,ctx)
    return candidates(ps,cand,base,cap,rgb,weak,[],ctx),candidates(ps,cand,base,cap,rgb,weak,lines,ctx)

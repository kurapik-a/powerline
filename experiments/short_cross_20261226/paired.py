"""Conservative paired side recovery and risk checks on short connections."""
from final_policy import *
def compact(edges,stats,plus=False):
    out={}
    for e,v in edges.items():
        z=stats.get(e)
        if z and z['d']<=10:
            asymmetric=z['lo']<25 and z['hi']>=4*z['lo']
            hit=z['d']<1 and z['par']<.8
            kink=z['rms']>1.5 and z['align']<.7
            weak=z['heat']<.55 and (asymmetric or z['step']>2)
            crowded=z['near']<=5 and asymmetric and 8<=z['angle']<15
            if plus=='anchored':
                # Two stable line bodies give more evidence than an unstable tiny gap.
                if hit or (z['lo']<24 and (kink or (weak and (z['near']<=5 or z['d']<=6)))):continue
            elif hit or kink or weak or (plus and crowded):continue
        out[e]=v
    return out

def paired_only(ps,opts):
    if not opts:return []
    rows,extra=opts
    return [v for v in rows if v[1]//2>=len(ps)],extra

def associate_paired(ps,cand,base,cap,rgb,weak,plus=False):
    short=compact(cap,edge_data(ps,cand,cap,set(cap)-set(base)),plus)
    opts=paired_only(ps,rescue(ps,cand,base,cap,rgb,weak))
    paths,sel=attach(ps,short,opts,limit=1)
    return paths,sel,assemble(paths,sel,dict(zip(cand[0],cand[4])))

def decode(paths,maps,rgb,bundle,plus='anchored'):
    """Input M0 paths, frozen predictions, RGB and train64 model. No labels needed."""
    from safe import associate
    from features import trace_maps
    _,info=g.solve_bv_physcat_v3(paths,maps,bundle)
    base={(r['a'],r['b']):r['visible_bridge'] for r in info['links']}
    cand=g.extract_physcat_v3_candidates(paths,maps)
    _,cap=associate(paths,cand,base,rgb,mode='combined',curve_limit=72)
    weak,_=trace_maps(maps,.18,5)
    return associate_paired(paths,cand,base,cap,rgb,weak,plus)

"""Guarded alternatives. No dependence on filename, regime or GT."""
from policy import proposals,propose_free,choose,assemble
from texture import texture
import numpy as np
from scipy.spatial import cKDTree

def extra_options(paths,cand,base,curve,rgb):
    es,V,D,X,br,ds=cand
    free=propose_free(cand,base,'none',curve)
    smooth={e:z for e,z in curve.items() if e in free and texture(rgb,*e,ds)[2]<8.}
    supported=propose_free(cand,base,'none',smooth)
    short=propose_free(cand,base,'short',{})
    evidence=propose_free(cand,base,'evidence',{})
    limited={}
    dense={}
    for e,option in evidence.items():
        i=es.index(e)
        v=V[i]
        a,b=e
        rest=[p for j,p in enumerate(paths) if j not in (a//2,b//2)]
        near=cKDTree(np.concatenate(rest)).query([ds[a]['pos'],ds[b]['pos']])[0] if rest else [100,100]
        # Dense overlap: do not extend through a competing ridge within two pixels.
        if D[i]>3 and max(near)<2:continue
        if e in short or (1-v[0]>.97 and X[i,1]>.7 and v[6]<.6):limited[e]=option
        if max(near)>=4 or v[6]<.5:dense[e]=option
    return dict(smooth=supported,protected={**supported,**limited},local=limited,
                conservative={**supported,**dense},combined={**supported,**short})
def associate(paths,cand,base,rgb,mode='protected',curve_limit=100):
    curves=proposals(cand[-1])
    opts=extra_options(paths,cand,base,curves,rgb)[mode]
    # Cap acceptance only, leaving the full proposal set as context.
    opts={e:v for e,v in opts.items() if v[1] or curves[e][3]<=curve_limit}
    selected=choose(base,opts,len(paths))
    return assemble(paths,selected,dict(zip(cand[0],cand[4]))),selected

def decode(paths,maps,rgb,bundle,mode='combined',curve_limit=72):
    """Call after the frozen front-end tracer. No labels or regime IDs are required."""
    from policy import g
    _,info=g.solve_bv_physcat_v3(paths,maps,bundle)
    base={(r['a'],r['b']):r['visible_bridge'] for r in info['links']}
    cand=g.extract_physcat_v3_candidates(paths,maps)
    pi,sel=associate(paths,cand,base,rgb,mode,curve_limit)
    return pi,[dict(a=a,b=b,visible_bridge=v,added=(a,b) not in base) for (a,b),v in sel.items()]

"""For ext_val11, pass raw (pre-assembly) paths and the selected endpoint-ID dict.
Never reconstruct IDs from merged output coordinates. The legacy coverage rule is
reported alongside the nearest-instance vote used for paired comparisons.
"""
from links import ext_owners,category
from p0_replay import original_cover
from eval_ext_val15 import score_predictions
from collections import Counter
def score_linked(pred_groups,gt_doc,raw_paths,selected,scale_tol=1.):
    if scale_tol<=0:raise ValueError('invalid scale')
    used=set()
    for a,b in selected:
        if min(a,b)<0 or max(a,b)>=2*len(raw_paths) or a//2==b//2 or a in used or b in used:
            raise ValueError('invalid or reused raw endpoint')
        used.update((a,b))
    out=score_predictions(pred_groups,gt_doc,[],scale_tol)
    for suffix,tol in [('nat',4),('eq',4*scale_tol)]:
        for prefix,fn in [('',ext_owners),('coverage_',original_cover)]:
            own=fn(raw_paths,gt_doc,tol)
            c=Counter(category(own,e) for e in selected)
            known=c['same']+c['cross']
            out[prefix+'link_same_'+suffix]=c['same']
            out[prefix+'link_cross_'+suffix]=c['cross']
            out[prefix+'link_unk_'+suffix]=c['unknown']
            out[prefix+'cwsr_'+suffix]=100*c['cross']/known if known else None
    return out
if __name__=='__main__':
    import numpy as np
    from policy import assemble
    doc={'instances':[{'fragments':[{'polyline_xy':[[0,y],[100,y]]}]} for y in (0,20)]}
    paths=[np.array([[0.,0],[35,0]]),np.array([[55.,0],[100,0]]),np.array([[55.,20],[100,20]]),np.array([[55.,90],[100,90]])]
    for b,expected in [(2,0),(4,100),(6,None)]:
        for vis in [False,True]:
            e=(1,b)
            sel={e:vis}
            pred=assemble(paths,sel,{e:dict(dist=20,cat_pts=np.linspace(paths[0][-1],paths[b//2][0],10))})
            out=score_linked(pred,doc,paths,sel,2)
            assert all(out[p+'cwsr_'+u]==expected for p in ('','coverage_') for u in ('nat','eq'))
    assert score_linked([[p] for p in paths],doc,paths,{})['cwsr_nat'] is None
    for bad in [{(1,9):True},{(1,2):True,(1,4):False}]:
        try:score_linked([],doc,paths,bad)
        except ValueError:continue
        raise AssertionError('accepted invalid link')
    print('9 checks passed')

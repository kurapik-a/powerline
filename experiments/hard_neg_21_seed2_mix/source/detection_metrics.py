"""Versioned detection protocol independent of training assignment and representation."""
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from data import ROOT
sys.path.insert(0,str(ROOT/'tools'))
from m2_representation_study import metrics, resample


def maximum_valid_matching(valid,cost):
    if not valid.size:return []
    # Each valid edge costs <1. One invalid edge costs much more than all valid edges.
    c=np.where(valid,cost/(1+cost),1e6)
    ii,jj=linear_sum_assignment(c)
    return [(int(i),int(j)) for i,j in zip(ii,jj) if valid[i,j]]


def counts(tp,npred,ngt):
    p=tp/npred if npred else 0.;r=tp/ngt if ngt else 0.
    return {'tp':tp,'fp':npred-tp,'fn':ngt-tp,'pred':npred,'gt':ngt,
            'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.}


def score_image(pred,truth,thresholds=(2,4,8),width=864,height=648):
    """pred/truth: lists of physical instances, each a list of visible polylines."""
    pp=[p for inst in pred for p in inst];gg=[g for inst in truth for g in inst]
    pi=np.repeat(np.arange(len(pred)),[len(x) for x in pred])
    gi=np.repeat(np.arange(len(truth)),[len(x) for x in truth])
    shape=(len(pp),len(gg));mean=np.full(shape,np.inf);p95=mean.copy();end=mean.copy();cache={}
    if pp and gg:
        pa=np.stack([resample(x,count=32) for x in pp]);ga=np.stack([resample(x,count=32) for x in gg])
        direct=np.linalg.norm(pa[:,None]-ga[None],axis=-1).mean(-1)
        reverse=np.linalg.norm(pa[:,None]-ga[None,:,::-1],axis=-1).mean(-1)
        coarse=np.minimum(direct,reverse)
        e1=np.maximum(np.linalg.norm(pa[:,None,0]-ga[None,:,0],axis=-1),np.linalg.norm(pa[:,None,-1]-ga[None,:,-1],axis=-1))
        e2=np.maximum(np.linalg.norm(pa[:,None,0]-ga[None,:,-1],axis=-1),np.linalg.norm(pa[:,None,-1]-ga[None,:,0],axis=-1))
        flipped=e2<e1;end=np.minimum(e1,e2)
    else:
        coarse=np.zeros(shape);flipped=np.zeros(shape,dtype=bool)

    def exact(i,j):
        if (i,j) not in cache:
            ref=gg[j][::-1].copy() if flipped[i,j] else gg[j]
            cache[i,j]=metrics(ref,pp[i],spacing=1.)
        return cache[i,j]

    # Endpoint constraint is necessary for any accepted edge, so this pruning is exact.
    for i,j in zip(*np.where(end<=2*max(thresholds))):
        m=exact(int(i),int(j));mean[i,j]=m['mean_px'];p95[i,j]=m['p95_px']
    result={'instances_gt':len(truth),'instances_pred':len(pred),'fragments_gt':len(gg),'fragments_pred':len(pp),
            'empty_pred_instances':sum(not x for x in pred),'detection':{}}
    for threshold in thresholds:
        valid=(mean<=threshold)&(p95<=2*threshold)&(end<=2*threshold)
        fm=maximum_valid_matching(valid,np.where(np.isfinite(mean),mean,0))
        iv=np.zeros((len(pred),len(truth)),dtype=bool);ic=np.zeros(iv.shape)
        for a,inst in enumerate(pred):
            ai=np.flatnonzero(pi==a)
            for b,gt in enumerate(truth):
                if not inst or len(inst)!=len(gt):continue
                bi=np.flatnonzero(gi==b);sub=np.ix_(ai,bi)
                matched=maximum_valid_matching(valid[sub],np.where(np.isfinite(mean[sub]),mean[sub],0))
                if len(matched)==len(inst):
                    iv[a,b]=True;ic[a,b]=np.mean([mean[ai[i],bi[j]] for i,j in matched])
        im=maximum_valid_matching(iv,ic)
        accepted=[exact(i,j) for i,j in fm]
        result['detection'][str(threshold)]={'fragment':counts(len(fm),len(pp),len(gg)),
            'instance':counts(len(im),len(pred),len(truth)),
            'fragment_matches':[{'pred_fragment':i,'gt_fragment':j,'pred_instance':int(pi[i]),'gt_instance':int(gi[j]),**exact(i,j)} for i,j in fm],
            'instance_matches':im,
            'matched_fragment_mean_px':float(np.mean([m['mean_px'] for m in accepted])) if accepted else None}
        if threshold==4:
            # Association diagnostics among geometrically accepted fragments only.
            merges=sum(len({int(gi[j]) for i,j in fm if pi[i]==a})>1 for a in range(len(pred)))
            splits=sum(len({int(pi[i]) for i,j in fm if gi[j]==b})>1 for b in range(len(truth)))
            result['association_at4px']={'pred_instances_covering_multiple_gt_instances':merges,
                                        'gt_instances_split_across_multiple_pred_instances':splits}
    diag=[]
    if coarse.size:
        ii,jj=linear_sum_assignment(coarse)
        for i,j in zip(ii,jj):diag.append({'pred_fragment':int(i),'gt_fragment':int(j),**exact(int(i),int(j))})
    result['ungated_fragment_assignment_diagnostic']=diag
    result['ungated_mean_px']=float(np.mean([m['mean_px'] for m in diag])) if diag else None
    result['ungated_mean_normalized_diagonal']=result['ungated_mean_px']/np.hypot(width,height) if diag else None
    return result


def aggregate(rows,thresholds=(2,4,8)):
    total={}
    for threshold in thresholds:
        t=str(threshold);total[t]={}
        for level in ['fragment','instance']:
            entries=[r['detection'][t][level] for r in rows]
            total[t][level]=counts(sum(x['tp'] for x in entries),sum(x['pred'] for x in entries),sum(x['gt'] for x in entries))
        accepted=[f for r in rows for f in r['detection'][t]['fragment_matches']]
        total[t]['tp_fragment_geometry']={k:float(np.mean([f[k] for f in accepted])) if accepted else None for k in ['mean_px','p95_px','endpoint_px']}
    all_diag=[f for r in rows for f in r['ungated_fragment_assignment_diagnostic']]
    empty=[r for r in rows if r['instances_gt']==0]
    return {'images':len(rows),'detection':total,
            'image_mean_absolute_instance_count_error':float(np.mean([abs(r['instances_pred']-r['instances_gt']) for r in rows])) if rows else 0.,
            'image_mean_absolute_fragment_count_error':float(np.mean([abs(r['fragments_pred']-r['fragments_gt']) for r in rows])) if rows else 0.,
            'empty_images':len(empty),'empty_image_false_positive_instances':sum(r['instances_pred'] for r in empty),
            'association_at4px':{k:sum(r['association_at4px'][k] for r in rows) for k in ['pred_instances_covering_multiple_gt_instances','gt_instances_split_across_multiple_pred_instances']} if 4 in thresholds else None,
            'ungated_matched_fragment_count':len(all_diag),
            'ungated_matched_fragment_mean_px':float(np.mean([f['mean_px'] for f in all_diag])) if all_diag else None,
            'ungated_image_mean_normalized_diagonal':float(np.mean([r['ungated_mean_normalized_diagonal'] for r in rows if r['ungated_mean_normalized_diagonal'] is not None])) if all_diag else None,
            'note':'Ungated assignment diagnostics exclude unmatched fragments and ignore parent identity; never substitute for detection P/R/F1.'}

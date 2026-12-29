"""Summarize locked TTPLA test evaluations and image-paired percentile intervals."""
from grid import *
NAMES={'yolact':'YOLACT R50','mask':'Mask R-CNN R50-FPN','seg':'SegFormer-B0'}
def counts(a,mode):
    rows=csvload(L/a/(mode+'.csv'))
    return np.array([[int(r[k]) for k in ['ms4','n_pred_pts','gr4','n_gt_skel']] for r in rows if int(r['has_cable'])],dtype=float)
def aggregate(c):
    p=c[...,0]/np.maximum(1,c[...,1]);r=c[...,2]/np.maximum(1,c[...,3])
    return 200*p*r/np.maximum(1.e-9,p+r)
def report():
    out=[];paired=[]
    rng=np.random.default_rng(0)
    weights=rng.multinomial(217,np.full(217,1/217),size=5000).astype(float)
    for a in ARMS:
        obs={};boot={}
        for tag in ['short','selected']:
            z=read(L/a/(tag+'.json'))
            for kind in ['default','calibrated']:
                v=z[kind]
                sc,px,s0,p0=v['settings']
                key=tag+'_'+kind
                c=counts(a,key)
                assert c.shape==(217,4)
                obs[key]=float(aggregate(c.sum(0)));boot[key]=aggregate(weights@c)
                out.append(dict(model=NAMES[a],condition=key,epoch=z['epoch'],seed=0,
                    score=sc if a!='seg' else '',pixel=px,iou_score=s0 if a!='seg' else '',iou_pixel=p0,
                    **{k:round(v[k],5) for k in ['skel_p4','skel_r4','skel_f1_4','skel_f1_8','IoU','pixel_F1','joint_IoU','bright','dark','no_paths','empty_fp_paths','empty_fp_arc_864']},
                    **z['ap']))
        for later,earlier in [('short_calibrated','short_default'),('selected_default','short_default'),('selected_calibrated','selected_default'),('selected_calibrated','short_calibrated'),('selected_calibrated','short_default')]:
            lo,hi=np.percentile(boot[later]-boot[earlier],[2.5,97.5])
            paired.append(dict(model=NAMES[a],later=later,earlier=earlier,delta_pp=round(obs[later]-obs[earlier],5),p025=round(float(lo),5),p975=round(float(hi),5)))
    savecsv(L/'comparison.csv',out);savecsv(L/'paired.csv',paired)
    for r in out:
        print(*[r[k] for k in ['model','condition','epoch','score','pixel','skel_f1_4','IoU','segmAP','bboxAP','bboxAP50','empty_fp_arc_864']])

if __name__=='__main__':report()


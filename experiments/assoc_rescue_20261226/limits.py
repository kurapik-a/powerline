from inspect_cases import *
from safe import associate
from texture import make_rgb
from prepare import patch,write
from detection_metrics import score_image
import pandas as pd
import torch
from summary import stack,report,stats,put,intervals

def main():
    torch.set_num_threads(1)
    rgb=make_rgb()
    prev=stack('images')
    rows=[];curved=[];extra=[]
    for file in sorted(D.glob('???/train.pkl')):
        group=file.parent.name
        bundle,_=load(file)
        for f in sorted(file.parent.glob('*_*.pkl')):
            doc,cuts,paths,_,cand=load(f)
            iid=doc['image_id']
            reg=f.name.split('_')[0]
            meta=dict(front=group[:2],seed=int(group[-1]),reg=reg,image=iid)
            with patch.object(g,'extract_physcat_v3_candidates',return_value=cand):
                _,info=g.solve_bv_physcat_v3(paths,{},bundle)
            base={(r['a'],r['b']):r['visible_bridge'] for r in info['links']}
            slots=assign(cuts,paths,sample_line)
            owners=[z[0] for z in g._assign_paths_to_gt(paths,doc)]
            memo={}
            for limit in [100,80,72,56]:
                pi,sel=associate(paths,cand,base,rgb[reg,iid],'combined',limit)
                assert set(base)<=set(sel) and len({e for p in sel for e in p})==2*len(sel)
                arm='cap'+str(limit)
                cnt,hit,_=measure(slots,[dict(a=a,b=b) for a,b in sel],owners)
                key=tuple(sorted(sel.items()))
                if key not in memo:
                    dr=score_image(pi,old.docs_to_truth(doc),width=doc['width'],height=doc['height'])
                    v={f'{lev}{t}_{field}':dr['detection'][str(t)][lev][field] for lev in ['instance','fragment'] for t in [2,4,8] for field in ['tp','pred','gt']}
                    v.update(abs_count=abs(len(pi)-len(doc['instances'])),complete=0,gap=0,ep_hit=0)
                    if reg=='val' and doc['instances'] and '032001' not in iid:
                        im,fr,ep=old.evaluate_integrity_single(doc,old.flatten_paths(pi),meta['seed'])
                        v.update(complete=int(im['complete']),gap=sum(int(r['gap']>=8) for r in fr),ep_hit=int((np.asarray(ep)<=4).sum()))
                    memo[key]=v
                rows.append({**meta,'arm':arm,**cnt,**memo[key]})
                for (a,b),vis in sel.items():
                    if (a,b) in base:continue
                    u,v=owners[a//2],owners[b//2]
                    extra.append({**meta,'arm':arm,'a':a,'b':b,'visible':vis,'d':geom(a,b,cand[-1])[0],
                                  'label':'unknown' if min(u,v)<0 else 'cross' if u!=v else 'same','hit':(a,b) in hit})
                from metrics import distances
                for i,(cut,pair) in enumerate(zip(cuts,slots)):
                    gt=np.array(cut['hidden_gt'])
                    sag=distances(gt[[len(gt)//2]],gt[[0,-1]])[0]
                    if sag>=.8:curved.append({**meta,'arm':arm,'cut':i,'hit':tuple(sorted(pair)) in hit})
        print(group,len(rows),flush=True)
    x=pd.DataFrame(rows)
    keys=['front','seed','reg','image']
    pd.testing.assert_frame_equal(x[x.arm=='cap100'].drop(columns='arm').set_index(keys).sort_index(),
                                  prev[prev.arm=='combined'].drop(columns='arm').set_index(keys).sort_index(),check_dtype=False)
    put(x,'limit_cases');put(pd.DataFrame(curved),'limit_curvature');put(pd.DataFrame(extra),'limit_edges')
    x=pd.concat([x,prev[prev.arm=='A4']],ignore_index=True)
    res=[]
    for (front,seed,reg,arm),u in x.groupby(['front','seed','reg','arm']):
        res.append(dict(front=front,seed=seed,reg=reg,arm=arm,**report(u)))
    per=pd.DataFrame(res)
    put(per,'limit_per_seed')
    put(stats(per,['front','reg','arm']),'limit_summary')
    write(N/'limits_verified.json',dict(replayed=474,limits=[56,72,80,100],cap100_equals_combined=True))
if __name__=='__main__':main()

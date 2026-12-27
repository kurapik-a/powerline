from mixed_eval import M,P,K,suite,ensure_data
from inputs import *
sys.path.insert(0,str(P))
from adaptive import decode_adaptive
assert Path(sys.modules['paired_eval'].__file__).resolve()==P/'paired_eval.py'
from reeval_b0_full import score_image as local_score,extra,ig,integrity_summary
from detection_metrics import score_image
from collections import Counter
from links import category,csvout
from unittest.mock import patch
from local_graph import length
def run(arm):
    info=read(M/'inputs.json')
    assert info['bundle']==sha(P/'cache/v20/fit.pkl')
    bundle=load(P/'cache/v20/fit.pkl')
    raw=[];post=[];rows=[];audit=[];region={}
    ig.fragments,ig.images,ig.endpoints,ig.branches=[],[],[],[]
    (K/arm).mkdir(exist_ok=True)
    for reg,i,rgb,d,cuts in suite():
        f=(P/'cache/v20' if arm=='A' else K/arm)/f'{reg}_{i}.pkl'
        for tick in range(1200):
            if f.exists():break
            time.sleep(1)
        m=load(f)
        if arm=='A':m=m[0]
        ps,_=trace_maps(m,.35,12.)
        paths,sel,pi=decode_adaptive(m,rgb,bundle)
        assert len(paths)>=len(ps) and all(np.array_equal(p,q) for p,q in zip(ps,paths))
        ins=score_image(pi,old.docs_to_truth(d),thresholds=(4,),width=d['width'],height=d['height'])['detection']['4']['instance']
        owners=[q[0] for q in g._assign_paths_to_gt(paths,d)]
        counts=Counter(category(owners,e) for e in sel)
        c,_,_=measure(assign(cuts,paths,sample_line) if cuts else [],[dict(a=a,b=b) for a,b in sel],owners)
        assert (counts['cross'],counts['unknown'])==(c['cross'],c['unknown'])
        for (a,b),vis in sel.items():
            audit.append(dict(arm=arm,reg=reg,image=i,a=a,b=b,visible=int(vis),ownerA=owners[a//2],ownerB=owners[b//2],label=category(owners,(a,b))))
        rows.append(dict(arm=arm,reg=reg,image=i,itp=ins['tp'],ifp=ins['fp'],ifn=ins['fn'],same=counts['same'],**c))
        if reg=='val':
            q,sub=local_score(d,ps)
            q['arc']=sum(float(length(p)) for p in ps)
            raw.append(q)
            post.append(local_score(d,[x for grp in pi for x in grp])[0])
            region.update(sub)
            if d['instances'] and '032001' not in i:
                with patch.object(ig,'pred',return_value=ps):ig.evaluate(d,0)
            write(K/arm/(i+'_display.json'),dict(paths=[x.tolist() for x in paths],groups=[[x.tolist() for x in grp] for grp in pi],links=[[int(a),int(b),bool(v),category(owners,(a,b))] for (a,b),v in sel.items()]))
    a=extra(raw);b=integrity_summary(0)
    assert len(raw)==22 and b['instances']==218 and b['fragments']==223 and a['short_fragments']==39
    def plain(x):
        return x.item() if isinstance(x,np.generic) else x
    r={k:plain(b[k]) for k in ['complete','whole','multi','gap','dup','hit','median','p90','unmatched']}
    r.update({k:round(100*a[k],4) for k in ['f1_2','f1_4','short_recall4']})
    r['short_ex1854']=round(100*extra([x for x in raw if '1854' not in x['image_id']])['short_recall4'],4)
    r['post_f1_4']=round(100*extra(post)['f1_4'],4)
    r['empty']={q['image_id']:[q['paths'],round(q['arc'],2)] for q in raw if not q['gt_points']}
    r['targets']={q['image_id']:round(100*q['gt_covered4']/q['gt_points'],2) for q in raw if any(t in q['image_id'] for t in ['1854','031501','063014','020214'])}
    r['regions']={k:plain(v) for k,v in region.items()}
    assert len(rows)==79 and len(r['empty'])==2
    csvout(M/f'{arm}_assoc.csv',rows)
    if audit:csvout(M/f'{arm}_links.csv',audit)
    csvout(M/f'{arm}_val.csv',[{k:v for k,v in q.items() if k not in ('fragments','instance_coverage4')} for q in raw])
    write(M/f'{arm}_monitor.json',r)
    print(arm,r['f1_4'],flush=True)
if __name__=='__main__':
    if sys.argv[1:]!=['A']:ensure_data()
    for tag in sys.argv[1:]:run(tag)

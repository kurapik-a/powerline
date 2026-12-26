from inspect_cases import *
from policy import proposals,propose_free,choose,assemble
from detection_metrics import score_image
from metrics import bridge_errors
import pandas as pd
from prepare import sha,write
import torch
from safe import extra_options
from texture import make_rgb
from collections import Counter

def evaluate(folder,rgb):
    bundle,_=load(folder/'train.pkl')
    ref=pd.read_csv(folder/'images.csv')
    ref=ref[ref.arm=='A4'].set_index(['reg','image'])
    audit={(r['reg'],r['image']):r for r in json.loads((folder/'edges.json').read_text()) if r['arm']=='A4'}
    rows=[];detail=[];changes=[]
    for file in sorted(folder.glob('*_*.pkl')):
        reg=file.name.split('_')[0]
        doc,cuts,paths,leg,cand=load(file)
        edges,V,dd,X,br,ds=cand
        iid=doc['image_id']
        meta=dict(front=folder.name[:2],seed=int(folder.name[-1]),reg=reg,image=iid)
        info=audit[reg,iid]
        slots=np.array(info['slots'],int).reshape(-1,2)
        owners=info['owners']
        curve=proposals(ds)
        cache=dict(zip(edges,br))
        vis=bundle['vis_head'].predict_proba(X) if edges else []
        visible={e:bool(d<=25 or p>=bundle['tau_vis']) for e,d,p in zip(edges,dd,vis)}
        base={tuple(e):visible[tuple(e)] for e in info['edges']}
        arms={'A4':base}
        for name,mode,on in [('curve','none',True),('short','short',False),('evidence','evidence',False),('joint','evidence',True),('loose','loose',True)]:
            opts=propose_free(cand,base,mode,curve if on else {})
            arms[name]=choose(base,opts,len(paths))
        for name,opts in extra_options(paths,cand,base,curve,rgb[reg,iid]).items():
            arms[name]=choose(base,opts,len(paths))
        memo={}
        for arm,sel in arms.items():
            links=[dict(a=a,b=b) for a,b in sel]
            cnt,hits,_=measure(slots,links,owners)
            key=tuple(sorted(sel.items()))
            if key not in memo:
                pi=assemble(paths,sel,cache)
                dr=score_image(pi,old.docs_to_truth(doc),width=doc['width'],height=doc['height'])
                v={f'{lev}{t}_{field}':dr['detection'][str(t)][lev][field] for lev in ['instance','fragment'] for t in [2,4,8] for field in ['tp','pred','gt']}
                v.update(abs_count=abs(len(pi)-len(doc['instances'])),complete=0,gap=0,ep_hit=0)
                if reg=='val' and doc['instances'] and '032001' not in iid:
                    im,fr,ep=old.evaluate_integrity_single(doc,old.flatten_paths(pi),meta['seed'])
                    v.update(complete=int(im['complete']),gap=sum(int(r['gap']>=8) for r in fr),ep_hit=int((np.asarray(ep)<=4).sum()))
                memo[key]=v
            row={**meta,'arm':arm,**cnt,**memo[key]}
            if arm=='A4':
                for k in [*cnt,*memo[key]]:assert row[k]==ref.loc[(reg,iid),k],(file,k,row[k],ref.loc[(reg,iid),k])
            rows.append(row)
            for (a,b),render in sel.items():
                if (a,b) in base:continue
                i,j=owners[a//2],owners[b//2]
                flag='unknown' if min(i,j)<0 else 'same' if i==j else 'cross'
                changes.append({**meta,'arm':arm,'a':a,'b':b,'render':render,'flag':flag,'dist':geom(a,b,ds)[0],'hit':(a,b) in hits})
            for k,(cut,pair) in enumerate(zip(cuts,slots)):
                e=tuple(sorted(map(int,pair)))
                gt=np.array(cut['hidden_gt'])
                from metrics import distances
                sag=distances(gt[[len(gt)//2]],gt[[0,-1]])[0]
                if sag<.8:continue
                obs=dict(matched=min(e)>=0,original=e in cache,expanded=e in cache or e in curve,hit=e in hits,
                         busy=bool(set(e)&set(i for q in base for i in q)),line=None,quad=None,bezier=None)
                if e in hits:
                    err=bridge_errors(g,paths,e,cut)
                    for m in ['line','quad','bezier']:obs[m]=err[m]
                detail.append({**meta,'arm':arm,'cut':k,'sag':sag,**obs})
    for table,s in [(rows,'images'),(detail,'curves'),(changes,'changes')]:
        old.write_csv(N/(folder.name+'_'+s+'.csv'),table)
    print(folder.name,'checked',len(rows),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    files=[f for f in sorted(D.glob('???')) if f.is_dir()]
    def snapshot():
        return {str(p.relative_to(D)):sha(p) for f in files for p in f.iterdir() if p.suffix in ['.pkl','.csv','.json']}
    before=snapshot()
    rgb=make_rgb()
    for f in files:evaluate(f,rgb)
    assert before==snapshot()
    write(N/'cache_sha.json',before)

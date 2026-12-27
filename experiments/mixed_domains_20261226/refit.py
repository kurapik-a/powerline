"""Secondary diagnostic only, matching P0's seed-0 train64 folds without changing front ends."""
from mixed_eval import M,P,K,weights,ensure_data,suite,digest
from inputs import *
sys.path.insert(0,str(P))
from adaptive import decode_adaptive
from detection_metrics import score_image
from links import csvout,category
from collections import Counter
import subprocess
def make(tag,tr):
    model=weights(tag)
    folder=K/('refit_'+tag)
    folder.mkdir(exist_ok=True)
    for d in tr:
        f=folder/(d['image_id']+'.pkl')
        if not f.exists():save(f,predict_maps(model,np.array(Image.open(d['image_path']).convert('RGB'))))
    del model
    torch.cuda.empty_cache()
def score(tag,tr):
    folder=K/('refit_'+tag)
    f=folder/'calibrated.pkl'
    if not f.exists():
        maps={d['image_id']:load(folder/(d['image_id']+'.pkl')) for d in tr}
        b=fit64(tr,maps,0)
        save(f,b)
        del maps
    bundle=load(f)
    rows=[]
    print(tag,bundle['tau_link'],bundle['tau_vis'],flush=True)
    for reg,i,rgb,d,cuts in suite():
        m=load(K/tag/f'{reg}_{i}.pkl')
        paths,sel,pi=decode_adaptive(m,rgb,bundle)
        ins=score_image(pi,old.docs_to_truth(d),thresholds=(4,),width=d['width'],height=d['height'])['detection']['4']['instance']
        owners=[q[0] for q in g._assign_paths_to_gt(paths,d)]
        counts=Counter(category(owners,e) for e in sel)
        c,_,_=measure(assign(cuts,paths,sample_line) if cuts else [],[dict(a=a,b=b) for a,b in sel],owners)
        rows.append(dict(arm=tag,reg=reg,image=i,itp=ins['tp'],ifp=ins['fp'],ifn=ins['fn'],same=counts['same'],**c))
    assert len(rows)==79
    csvout(M/f'refit_{tag}.csv',rows)
    write(M/f'refit_{tag}.json',dict(train=digest(tr),fit=sha(f),tau=float(bundle['tau_link']),vis=float(bundle['tau_vis'])))
if __name__=='__main__':
    ensure_data()
    tr,_=old.load_confirmed_docs()
    assert digest(tr)==read(M/'inputs.json')['train64']
    folds=[list(r) for r in np.array_split(np.random.default_rng(0).permutation(sorted(d['image_id'] for d in tr)),5)]
    assert folds==read(P/'v20.json')['folds']
    if len(sys.argv)>1:score(sys.argv[1],tr)
    else:
        jobs=[]
        for tag in 'DE':
            make(tag,tr)
            jobs.append(subprocess.Popen([sys.executable,__file__,tag]))
        assert [p.wait() for p in jobs]==[0,0]

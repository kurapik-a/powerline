import os,sys,json,hashlib,pickle
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
S=R/'PowerLine-Curve-Detection'
sys.path[:0]=[str(S),str(R/'tools')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from PIL import Image
from light_hr_3seeds_run import get_ckpt_path,build_model_3s,set_seed,state_digest,protected_hashes,verify_frozen_integrity,predict_maps
import bv_physcat_run as old
import bv_physcat_v3_graph as g
from local_graph import trace_maps,connect_paths
from unittest.mock import patch
from functools import partial
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def save(p,x):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:pickle.dump(x,f,protocol=5)
    tmp.replace(p)
def load(p):
    with p.open('rb') as f:return pickle.load(f)
def prepare():
    torch.set_num_threads(1)
    verify_frozen_integrity()
    tr,va=old.load_confirmed_docs()
    assert (len(tr),len(va))==(64,22)
    suite,manifest=old.build_m4a_suite(va)
    assert manifest==json.loads((D.parent/'bv_physcat_assoc_v3_20261225/m4a_benchmark_manifest.json').read_text())
    write(D/'m4a.json',manifest)
    files=[old.TRAIN_DIR/'train.csv',old.VAL_DIR/'manifest.csv',*S.glob('*.py')]
    for docs,folder in [(tr,old.TRAIN_DIR/'train'),(va,old.VAL_DIR/'new')]:
        for d in docs:files.extend([folder/(d['image_id']+'.json'),Path(d['image_path'])])
    jobs=[(a,s,get_ckpt_path(a,s)) for a in ['L4_thinline_hrnet','C0_vgg512_base'] for s in range(3)]
    files.extend(p for _,_,p in jobs)
    def snapshot():return {**protected_hashes(),**{str(p.relative_to(R)) if p.is_absolute() else str(p):sha(p) for p in files}}
    pre=snapshot()
    if (D/'inputs.json').exists():assert pre==json.loads((D/'inputs.json').read_text(encoding='utf8'))
    else:write(D/'inputs.json',pre)
    for a,s,p in jobs:
        out=D/(a[:2]+str(s))
        out.mkdir(exist_ok=True)
        if (out/'ready.json').exists():continue
        print(out.name,'start',flush=True)
        set_seed(s)
        model=build_model_3s(a,pretrained=False)
        state=torch.load(str(p),map_location='cpu',weights_only=True)
        digest=state_digest(state)
        assert digest==json.loads((p.parent/'train_summary.json').read_text())['final_state_sha256']
        model.load_state_dict(state)
        model.cuda().eval()
        def infer(d):return predict_maps(model,np.asarray(Image.open(d['image_path']).convert('RGB')))
        if not (out/'train.pkl').exists():
            maps={d['image_id']:infer(d) for d in tr}
            print(out.name,'train maps ready',flush=True)
            data=g.build_onpolicy_v3_data(tr,maps,seed=s)
            del maps
            with patch.object(g,'build_onpolicy_v3_data',return_value=data):
                bundle=g.fit_bv_physcat_v3_bundle(tr,{},seed=s)
            save(out/'train.pkl',(bundle,data))
        bundle,_=load(out/'train.pkl')
        for reg,items in [('val',[(d,[],None) for d in va])]+[(reg,[(d,c,x) for x,d,c in cases.values()]) for reg,cases in suite.items()]:
            for d,c,x in items:
                f=out/(reg+'_'+d['image_id']+'.pkl')
                if f.exists():continue
                m=infer(d) if x is None else predict_maps(model,x)
                paths,_=trace_maps(m,threshold=.35,min_length=12.)
                legacy=connect_paths(paths,m,relation=None,threshold=.5)
                candidates=g.extract_physcat_v3_candidates(paths,m,max_gap=g.MAX_GAP_DEFAULT)
                save(f,(d,c,paths,legacy,candidates))
            print(out.name,reg,flush=True)
        write(out/'ready.json',dict(arm=a,seed=s,state=digest,cv=bundle['cv_metrics'],weights=bundle['weights']))
        del model
    assert snapshot()==pre
    write(D/'prepared.json',dict(inputs=len(pre),protected=len(protected_hashes()),test_sealed=True))
if __name__=='__main__':prepare()

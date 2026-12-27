import sys,json,time,inspect
from pathlib import Path
from PIL import Image
O=Path(__file__).resolve().parent
E=O.parent
R=E.parent
V=E/'l4_hn_ms_v2_3seeds_20261226'
X=E/'ext_val15_prep_20261226'
sys.path[:0]=[str(E/f) for f in ('short_cross_20261226','c2f_corridor_img61_20261226','ext_val15_prep_20261226')]
from features import *
from run_c2f61 import build_global_corridor,FLOOR_WEIGHT,COARSE_SIDE
torch.set_num_threads(1)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
items=read(X/'ext_val11_manifest.json')['items']
def cases(va):
 for d in va:yield 'val',d['image_id'],np.array(Image.open(d['image_path']).convert('RGB')),d,[]
 suite,_=old.build_m4a_suite(va)
 for reg,part in suite.items():
    for i,(rgb,d,cuts) in part.items():yield reg,i,rgb,d,cuts
 for r in items:
    p=R/r['annotation_file']
    assert sha(p)==r['annotation_sha256']
    yield 'ext',r['id'],np.array(Image.open(R/r['rgb_png']).convert('RGB')),read(p),[]
def fit64(tr,maps,s):
    # Split the same ordered list of 64 images even if some produced no training edges.
    src=inspect.getsource(g.fit_bv_physcat_v3_bundle)
    assert src.count('sorted(set(G.tolist()))')==1
    env=vars(g).copy()
    exec(src.replace('sorted(set(G.tolist()))',"sorted(d['image_id'] for d in train_docs)"),env)
    return env['fit_bv_physcat_v3_bundle'](tr,maps,seed=s,n_folds=5)
def main():
 tr,va=old.load_confirmed_docs()
 assert (len(tr),len(va),len(items))==(64,22,11)
 for s in range(3):
    for a in ['v2','base']:
        tag=a+str(s)
        out=O/'cache'/tag
        out.mkdir(exist_ok=True,parents=True)
        set_seed(s)
        p=V/f'seed{s}/fine_final.pt' if a=='v2' else get_ckpt_path('L4_thinline_hrnet',s)
        model=build_model_3s('L4_thinline_hrnet',pretrained=False)
        model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        state=state_digest(model.state_dict())
        assert state==read(p.parent/'train_summary.json')['final_state_sha256']
        model.cuda().eval()
        f=out/'fit.pkl'
        if not f.exists():
            maps={d['image_id']:predict_maps(model,np.array(Image.open(d['image_path']).convert('RGB'))) for d in tr}
            b=fit64(tr,maps,s)
            del maps
            save(f,b)
        b=load(f)
        write(O/f'{tag}.json',dict(path=str(p),weight=sha(p),state=state,seed=s,fit=sha(f),tau=float(b['tau_link']),vis=float(b['tau_vis']),folds=[list(t) for t in np.array_split(np.random.default_rng(s).permutation(sorted(d['image_id'] for d in tr)),5)]))
        print(tag,'fit',b['tau_link'],flush=True)
        for reg,i,rgb,d,cuts in cases(va):
            f=out/f'{reg}_{i}.pkl'
            if f.exists():continue
            h,w=rgb.shape[:2]
            scale=1.
            m=predict_maps(model,rgb)
            if reg=='ext' and max(w,h)>1000:
                scale=max(w,h)/COARSE_SIDE
                small=np.array(Image.fromarray(rgb).resize((round(w/scale),round(h/scale)),Image.Resampling.BICUBIC))
                corridor,_=build_global_corridor(predict_maps(model,small)['heat'][0],(h,w))
                m['heat']=(m['heat']*(FLOOR_WEIGHT+(1-FLOOR_WEIGHT)*corridor)[None]).astype(np.float32)
            save(f,(m,scale))
            del m
        del model
        torch.cuda.empty_cache()
        print(tag,'ready',flush=True)
if __name__=='__main__':main()

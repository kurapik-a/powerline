"""Rebuild A4 from cached model features, without reading diagnostic owner labels for decisions."""
from inspect_cases import *
from safe import associate
from texture import make_rgb
from prepare import patch,write
import pandas as pd
from detection_metrics import score_image
import torch

def replay():
    torch.set_num_threads(1)
    rgb=make_rgb()
    checked=0
    for f in sorted(D.glob('???/train.pkl')):
        bundle,_=load(f)
        folder=f.parent
        expected=pd.read_csv(N/(folder.name+'_images.csv'))
        expected=expected[expected.arm=='protected'].set_index(['reg','image'])
        for cache in sorted(folder.glob('*_*.pkl')):
            d,_,paths,_,cand=load(cache)
            reg=cache.name.split('_')[0]
            iid=d['image_id']
            with patch.object(g,'extract_physcat_v3_candidates',return_value=cand):
                _,info=g.solve_bv_physcat_v3(paths,{},bundle)
            base={(r['a'],r['b']):r['visible_bridge'] for r in info['links']}
            pi,sel=associate(paths,cand,base,rgb[reg,iid])
            assert set(base)<=set(sel)
            assert len({e for p in sel for e in p})==2*len(sel)
            assert all(vis==base[e] for e,vis in sel.items() if e in base)
            ref=expected.loc[reg,iid]
            assert len(sel)==ref.links
            pred=score_image(pi,old.docs_to_truth(d),width=d['width'],height=d['height'])
            for t in '248':
                for k in ['tp','pred','gt']:
                    assert pred['detection'][t]['instance'][k]==ref['instance'+t+'_'+k]
            checked+=1
        print(folder.name,checked,flush=True)
    assert checked==474
    write(N/'replay.json',{'cases':checked,'arm':'protected','verified':True})
if __name__=='__main__':replay()

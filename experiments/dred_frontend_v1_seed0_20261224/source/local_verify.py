"""Post-run reload, coverage and deterministic geometry checks; no tuning."""
import copy, json
import numpy as np
import torch
from local_run import OUT, dump, seed, load_documents, LocalStore, LocalDetector, predict_maps
from local_data import build_target, sha256
from local_graph import trace_maps, connect_paths, candidate_edges
from local_relation import RelationHead

def main():
    seed();docs,_=load_documents();selection=json.loads((OUT/'selection.json').read_text());epoch=selection['best_epoch'];folder=OUT/f'epoch_{epoch:03d}'
    model=LocalDetector(False).cuda();model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
    head=RelationHead().cuda();head.load_state_dict(torch.load(folder/'relation.pt',weights_only=True))
    store=LocalStore(docs,OUT/'target_cache');checked=[]
    chosen=[docs['val'][0],next(d for d in docs['val'] if not d['instances'])]
    for d in chosen:
        maps=predict_maps(model,store.get(d)['rgb']);assert all(np.isfinite(v).all() for v in maps.values())
        paths,_=trace_maps(maps)
        for arm,rel in [('geometry',None),('learned',head)]:
            pred,_=connect_paths(paths,maps,rel);saved=json.loads((folder/'val'/arm/'predictions'/f"{d['image_id']}.json").read_text())
            assert len(pred)==len(saved)
            for a,b in zip(pred,saved):
                assert len(a)==len(b)
                for p,q in zip(a,b):assert np.allclose(p,q,atol=1e-5)
        checked.append(d['image_id'])
    d={'height':96,'width':96,'instances':[{'fragments':[{'polyline_xy':[[10,10],[80,80]]}]},
         {'fragments':[{'polyline_xy':[[10,80],[80,10]]}]}]}
    t=build_target(d);assert t['valid'][45,45]==0
    reverse=copy.deepcopy(d)
    for ins in reverse['instances']:
        for f in ins['fragments']:f['polyline_xy']=f['polyline_xy'][::-1]
    r=build_target(reverse)
    assert np.allclose(t['heat'],r['heat'],atol=1e-3)
    mask=(t['heat']>.1)&t['valid'].astype(bool)
    assert np.allclose(t['direction'][:,mask],r['direction'][:,mask],atol=1e-3)
    d['instances'][1]['fragments'][0]['polyline_xy']=[[10,15],[80,85]]
    t=build_target(d);assert set(np.unique(t['ids']))=={0,1,2}
    # Reversing both endpoints and swapping paths cannot change an edge score.
    paths=[np.array([[10.,20.],[40.,20.]]),np.array([[50.,20.],[90.,20.]])]
    rng=np.random.default_rng(7);maps={'heat':rng.random((1,100,100),dtype=np.float32),'embedding':rng.normal(size=(8,100,100)).astype(np.float32)}
    _,x=candidate_edges(paths,maps);_,y=candidate_edges([paths[1][::-1],paths[0][::-1]],maps)
    assert np.allclose(x,y,atol=1e-5) and np.allclose(head.probability(x),head.probability(y),atol=1e-5)
    sources={p.name:sha256(p) for p in (OUT/'source').glob('*.py')}
    result={'reload_prediction_agreement_images':checked,'finite_full_image_outputs':True,'crossing_unique_identity_masked':True,
            'reverse_direction_target_invariance':True,'parallel_lines_separate_targets':True,'learned_relation_exchange_invariance':True,
            'source_sha256':sources,'model_sha256':sha256(folder/'model.pt'),'relation_sha256':sha256(folder/'relation.pt')}
    dump(OUT/'verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

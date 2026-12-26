from paired import decode,make_rgb
from features import *
from scoring import score
import pandas as pd
torch.set_num_threads(1)
rgb=make_rgb()
n=0
for group in ('L40','L41','L42','C00','C01','C02'):
    info=json.loads((D/group/'ready.json').read_text())
    a,s=info['arm'],info['seed']
    set_seed(s)
    model=build_model_3s(a,pretrained=False)
    model.load_state_dict(torch.load(get_ckpt_path(a,s),map_location='cpu',weights_only=True))
    assert state_digest(model.state_dict())==info['state']
    model.cuda().eval()
    bundle,_=load(D/group/'train.pkl')
    ref=pd.read_csv(W/(group+'_anchor.csv')).set_index(['reg','image'])
    for f in sorted((D/group).glob('*_1854*.pkl')):
        doc,cuts,_,_,_=load(f)
        reg,i=f.name.split('_')[0],doc['image_id']
        x=rgb[reg,i]
        maps=predict_maps(model,x)
        ps,_=trace_maps(maps)
        paths,sel,pi=decode(ps,maps,x,bundle)
        r=score(doc,cuts,paths,pi,sel,assign(cuts,paths,sample_line),[v[0] for v in g._assign_paths_to_gt(paths,doc)],reg,s)
        for k,v in r.items():
            assert ref.loc[(reg,i),k]==v,(group,reg,k,v,ref.loc[(reg,i),k])
        n+=1
    print(group,n,flush=True)
    del model
assert n==24
write(W/'replay.json',dict(cases=n,match=True,arm='anchored'))

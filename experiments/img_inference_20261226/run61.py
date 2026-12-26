import sys,json,csv,hashlib,time
from pathlib import Path
O=Path(__file__).resolve().parent
R=O.parents[1]
sys.path.insert(0,str(O.parent/'short_cross_20261226'))
from features import D,load,torch,trace_maps,build_model_3s,get_ckpt_path,state_digest,predict_maps,set_seed,sha,write,np
from paired import decode
from PIL import Image
torch.set_num_threads(1)
inv=O.parent/'img_audit_20261226/img_inventory.csv'
rows=[r for r in csv.DictReader(inv.open(encoding='utf-8-sig')) if not r['duplicate_of']]
assert len(rows)==61
head=D/'L40/train.pkl'
bundle,_=load(head)
out=O/'pred'
out.mkdir(exist_ok=True)
def pack(groups,links=()):
    return dict(groups=[[np.asarray(p,dtype=float).round(3).tolist() for p in g] for g in groups],links=links)
def log(*a):
    with (O/'run.log').open('a') as f:print(time.strftime('%H:%M:%S'),*a,file=f)
for name,arm in [('L4','L4_thinline_hrnet'),('C0','C0_vgg512_base'),('B0','B0-Full')]:
    set_seed(0)
    p=get_ckpt_path(arm,0)
    state=torch.load(p,map_location='cpu',weights_only=True)
    model=build_model_3s(arm,pretrained=False)
    model.load_state_dict(state)
    digest=state_digest(model.state_dict())
    assert digest==json.loads((p.parent/'train_summary.json').read_text(encoding='utf8'))['final_state_sha256']
    write(O/(name+'.json'),dict(model=arm,seed=0,path=str(p),state=digest,weights=sha(p),head=sha(head),inventory=sha(inv),torch=torch.__version__))
    model.cuda().eval()
    for i,r in enumerate(rows,1):
        im=Image.open(O/f'rgb/{i:02}.png').convert('RGB')
        assert hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()==r['pixel_sha256']
        for tag in ['864','native']:
            dest=out/f'{i:02}_{tag}_{name}.json'
            if dest.exists():continue
            log(dest.stem)
            a=im if tag=='native' else im.resize(tuple(round(t*864/max(im.size)) for t in im.size),Image.Resampling.BICUBIC)
            rgb=np.array(a)
            maps=predict_maps(model,rgb)
            ps,_=trace_maps(maps,.35,12.)
            data={'size':a.size,name:pack([[p] for p in ps])}
            if name=='L4':
                paths,sel,pi=decode(ps,maps,rgb,bundle)
                links=[[paths[u//2][-(u%2)].tolist(),paths[v//2][-(v%2)].tolist(),bool(z)] for (u,v),z in sel.items()]
                data['A']=pack(pi,links)
            del maps
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
            tmp.replace(dest)
    del model
    torch.cuda.empty_cache()
    log(name,'done')


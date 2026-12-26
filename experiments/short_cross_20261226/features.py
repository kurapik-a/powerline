import sys,json
from pathlib import Path
W=Path(__file__).resolve().parent
N=W.parent/'assoc_rescue_20261226'
sys.path.insert(0,str(N))
from inspect_cases import D,g,np,old,load,sample_line,assign,measure,geom
from prepare import save,write,sha,torch,trace_maps,build_model_3s,get_ckpt_path,state_digest,predict_maps,set_seed
from texture import make_rgb
def infer():
    torch.set_num_threads(1)
    rgb=make_rgb()
    paths={}
    for group in ['L40','C00','L41','C01','L42','C02']:
        out=W/group
        out.mkdir(exist_ok=True)
        info=json.loads((D/group/'ready.json').read_text())
        a,s=info['arm'],info['seed']
        set_seed(s)
        ck=get_ckpt_path(a,s)
        model=build_model_3s(a,pretrained=False)
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
        assert state_digest(model.state_dict())==info['state']
        model.cuda().eval()
        files=sorted((D/group).glob('*_*.pkl'),key=lambda f:('1854_' not in f.name,f.name))
        for f in files:
            dest=out/f.name
            if not dest.exists():
                d,_,ps,_,_=load(f)
                maps=predict_maps(model,rgb[f.name.split('_')[0],d['image_id']])
                strong,_=trace_maps(maps,.35,0)
                weak,_=trace_maps(maps,.18,5)
                weak2,_=trace_maps(maps,.10,5)
                save(dest,(maps['heat'][0].astype('float16'),strong,weak,weak2))
            paths[str(dest.relative_to(W))]=sha(dest)
        assert state_digest(model.state_dict())==info['state']
        write(out/'ready.json',dict(state=info['state'],file_sha=sha(ck),cases=len(files)))
        print(group,len(files),flush=True)
        del model
    write(W/'features.json',paths)
if __name__=='__main__':infer()

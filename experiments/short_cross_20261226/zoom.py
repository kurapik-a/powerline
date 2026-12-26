from features import *
import cv2
from metrics import distances
from local_graph import length
def view(x,mode):
    if 'enh' in mode:
        y=cv2.cvtColor(x,cv2.COLOR_RGB2LAB)
        y[:,:,0]=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(12,9)).apply(y[:,:,0])
        x=cv2.cvtColor(y,cv2.COLOR_LAB2RGB)
    z=2 if 'zoom' in mode else 1
    return cv2.resize(x,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC),z
def detect(model,x,mode):
    y,z=view(x,mode)
    maps=predict_maps(model,y)
    p,_=trace_maps(maps,.18,6*z)
    return [((q+.5)/z-.5) for q in p]
if __name__=='__main__':
    torch.set_num_threads(1)
    rgb=make_rgb()
    rows=[]
    for group in ['L40','C00','L41','C01','L42','C02']:
        info=json.loads((D/group/'ready.json').read_text())
        a,s=info['arm'],info['seed']
        set_seed(s)
        m=build_model_3s(a,pretrained=False)
        m.load_state_dict(torch.load(get_ckpt_path(a,s),map_location='cpu',weights_only=True))
        assert state_digest(m.state_dict())==info['state']
        m.cuda().eval()
        for f in sorted((D/group).glob('M4A*_1854*.pkl')):
            d,cuts,ps,_,_=load(f)
            reg=f.name.split('_')[0]
            x=rgb[reg,d['image_id']]
            _,st,w1,w2=load(W/group/f.name)
            choices={k:detect(m,x,k) for k in ['enh','zoom','enhzoom']}
            save(W/group/('zoom_'+f.name),choices)
            for key,paths in dict(cap72=[],short=st,weak=w1,weak2=w2,**choices).items():
                slots=assign(cuts,ps+paths,sample_line)
                for j,(cut,(l,r)) in enumerate(zip(cuts,slots)):
                    gt=np.array(cut['hidden_gt'])
                    if distances(gt[[len(gt)//2]],gt[[0,-1]])[0]<.8:continue
                    rows.append(dict(group=group,reg=reg,cut=j,view=key,left=l>=0,right=r>=0,both=min(l,r)>=0,n=len(paths)))
        old.write_csv(W/'zoom_probe.csv',rows)
        print(group,flush=True)
        del m

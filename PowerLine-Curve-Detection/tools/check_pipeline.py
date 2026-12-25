import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from data import ROOT,LABELS,read_sample,sample_curves
from model import CurveDetector
from loss import assign,criterion


def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    out=ROOT/'experiments/m3a_environment_20261025'
    out.mkdir(exist_ok=True)
    counts={'train':0,'val':0};instances=fragments=0;max_roundtrip=0.
    for path in sorted(LABELS.glob('*.json')):
        d=json.loads(path.read_text(encoding='utf-8'));counts[d['split']]+=1
        scale=np.array([d['width']-1,d['height']-1])
        for ins in d['instances']:
            instances+=1
            assert 0<len(ins['fragments'])<=5
            for f in ins['fragments']:
                fragments+=1
                for rep,key in [('bezier_4','shared_points'),('polyline_16','points')]:
                    r=f['representations'][rep]
                    error=np.abs(np.asarray(r[key+'_normalized'])*scale-np.asarray(r[key+'_xy'])).max()
                    max_roundtrip=max(max_roundtrip,float(error))
        assert len(d['instances'])<=64
    assert counts=={'train':64,'val':22} and max_roundtrip<1e-8
    result={'export_counts':counts,'instances':instances,'fragments':fragments,'max_coordinate_roundtrip_px':max_roundtrip,
            'device':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda}
    for rep in ['bezier_4','polyline_16']:
        n=13 if rep=='bezier_4' else 16
        # Scramble fragment slots and reverse curves: recover the correct physical instance.
        a=torch.stack((torch.full((n,),.2),torch.linspace(0,1,n)),1).cuda()
        b=a.clone();b[:,0]=.7;b[:,1]*=.4
        truth=[torch.stack((a,b))]
        points=torch.rand(1,3,5,n,2,device='cuda',requires_grad=True)
        with torch.no_grad(): points[0,1,3]=a.flip(0);points[0,1,0]=b
        output={'instance':torch.tensor([[-8.,8.,-8.]],device='cuda',requires_grad=True),
                'fragment':torch.full((1,3,5),-8.,device='cuda',requires_grad=True),'points':points}
        with torch.no_grad():output['fragment'][0,1,[0,3]]=8
        pairs=assign(output,truth,rep)
        assert len(pairs)==1 and pairs[0][0]==1 and pairs[0][2].tolist()==[3,0] and pairs[0][3].tolist()==[True,False]
        loss,record=criterion(output,truth,rep);loss.backward()
        assert record['geometry']<1e-7 and torch.isfinite(points.grad).all()
        empty,_=criterion(output,[],rep);assert torch.isfinite(empty)
        result[rep+'_assignment_reversal_empty']='passed'
    s=read_sample('1364_20240519_173100_1_0_2_1')
    model=CurveDetector(freeze_backbone=False).cuda().train()
    x=s['image'].cuda()
    target=[t.cuda() for t in s['target']]
    for amp in [False,True]:
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
            output=model(images=x,shape=s['shape'],padded_shape=s['padded_shape'])
        loss,_=criterion(output,target,'bezier_4');loss.backward()
        assert torch.isfinite(loss) and model.backbone.conv1.weight.grad is not None
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        result['amp' if amp else 'fp32']={'loss':float(loss.detach()),'backbone_gradient_norm':float(model.backbone.conv1.weight.grad.norm()),'finite_gradients':True}
    # Raw RGB to frozen-feature path must reproduce uncached inference.
    model.eval()
    with torch.no_grad():
        feat=model.features(x)
        direct=model(images=x,shape=s['shape'],padded_shape=s['padded_shape'])
        cached=model(features=feat,shape=s['shape'],padded_shape=s['padded_shape'])
        assert torch.allclose(direct['points'],cached['points'],atol=1e-6)
    result['raw_rgb_vs_feature_cache']='passed'
    result['peak_cuda_allocated_mb']=torch.cuda.max_memory_allocated()/2**20
    (out/'pipeline_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

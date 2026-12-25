import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image,ImageDraw
from data import ROOT,read_sample,sample_curves,LABELS
from augmentation import parameters,augment_sample
from selection import selection_key
from model import CurveDetector
from full_train import forward
from loss import criterion
from train import protected_hashes,dump


def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    out=ROOT/'experiments/m3a_augselect64_20261026'
    cfg=json.loads((ROOT/'PowerLine-Curve-Detection/configs/augselect64.json').read_text())
    before=protected_hashes();max_roundtrip=0.;max_commute=0.
    flip={'horizontal_flip':True,'photometric':False,'brightness':1.,'contrast':1.,'saturation':1.,'gamma':1.}
    ids=sorted((LABELS.parent/'train.txt').read_text(encoding='utf-8-sig').split())
    for rep in ['bezier_4','polyline_16']:
        for index,image_id in enumerate(ids):
            s=read_sample(image_id,rep);old=s['image'].clone();targets=[t.clone() for t in s['target']]
            a=augment_sample(s,flip);b=augment_sample(a,flip)
            assert torch.allclose(old,b['image'],atol=1e-6)
            assert torch.equal(s['image'],old)
            for original,transformed,back in zip(targets,a['target'],b['target']):
                max_roundtrip=max(max_roundtrip,float((original-back).abs().max()))
                expected=sample_curves(original,rep);expected[...,0]=1-expected[...,0]
                max_commute=max(max_commute,float((expected-sample_curves(transformed,rep)).abs().max()))
            p=parameters(cfg['augmentation'],cfg['seed'],1,index)
            assert p==parameters(cfg['augmentation'],cfg['seed'],1,index)
            augmented=augment_sample(s,p)
            assert torch.isfinite(augmented['image']).all()
            h,w=s['shape']
            assert not augmented['image'][...,h:,:].count_nonzero()
            assert not augmented['image'][...,:h,w:].count_nonzero()
            assert all(torch.equal(t,old_t) for t,old_t in zip(s['target'],targets))
    assert max_roundtrip<1e-6 and max_commute<1e-6
    val_id=(LABELS.parent/'val.txt').read_text(encoding='utf-8-sig').split()[0]
    try:augment_sample(read_sample(val_id,split='val'),flip)
    except ValueError:pass
    else:raise AssertionError('val augmentation accepted')
    def key(a,b,loss):return selection_key({'detection':{'4':{'instance':{'f1':a}},'8':{'instance':{'f1':b}}}},loss)
    assert key(.2,.3,9)>key(.1,.9,.01)
    assert key(.2,.5,9)>key(.2,.3,.01)
    assert key(.2,.5,1)>key(.2,.5,2)
    s=read_sample('373_20240519_003215_2_0_2_1');s['target']=[t.cuda() for t in s['target']]
    s=augment_sample(s,parameters(cfg['augmentation'],0,3,0))
    model=CurveDetector(freeze_backbone=False).cuda().train()
    loss,_=criterion(forward(model,s,True),s['target'],'bezier_4');loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # Real train-image previews. Ground truth is drawn from the transformed in-memory targets.
    for image_id in ['1364_20240519_173100_1_0_2_1','1711_20240520_133101_1_0_2_1']:
        s=read_sample(image_id);w,h=s['doc']['width'],s['doc']['height']
        photo={'horizontal_flip':False,'photometric':True,'brightness':.88,'contrast':1.12,'saturation':.95,'gamma':1.08}
        panels=[s,augment_sample(s,flip),augment_sample(s,photo),augment_sample(s,{**photo,'horizontal_flip':True})]
        canvas=Image.new('RGB',(w*2,(h+25)*2),'#171b23')
        for index,(sample,title) in enumerate(zip(panels,['Original','Horizontal flip','Mild photometric','Flip + photometric'])):
            mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
            rgb=(sample['image'][0,:,:h,:w]*std+mean).clamp(0,1).permute(1,2,0).numpy()
            im=Image.fromarray(np.round(rgb*255).astype(np.uint8));draw=ImageDraw.Draw(im)
            for target in sample['target']:
                for curve in sample_curves(target,'bezier_4').numpy()*[w-1,h-1]:draw.line([tuple(x) for x in curve],fill='#ffdb3d',width=2)
            x,y=index%2*w,index//2*(h+25);canvas.paste(im,(x,y+25));ImageDraw.Draw(canvas).text((x+4,y+6),title,fill='white')
        canvas.save(out/f'augmentation_preview_{image_id}.png')
    assert before==protected_hashes()
    result={'all_64_train_images_both_representations_checked':True,'normalized_coordinate_double_flip_max_error':max_roundtrip,
            'curve_sampling_affine_commutation_max_error':max_commute,'input_image_and_labels_unchanged':True,
            'padding_remains_zero':True,'val_augmentation_rejected':True,'selection_order_tests':'passed',
            'real_five_fragment_amp_backward':'passed','protected_file_hashes_unchanged':True}
    dump(out/'augmentation_checks.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()

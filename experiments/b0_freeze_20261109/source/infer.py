"""RGB-only inference; this module never opens annotation files."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
from model import CurveDetector
from evaluate import to_polyline


def load_model(checkpoint):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=state['config']
    model=CurveDetector(cfg['representation'],cfg['dim'],cfg['queries'],cfg['slots'],
                        cfg['freeze_backbone'],pretrained=False)
    model.load_state_dict(state['model']);model.cuda().eval()
    model.scope_warning=('Single-seed 64-train / 22-validation pilot; no independent test evaluation'
                         if cfg.get('protocol_version')=='m3a_detection_v1' else
                         'Four-training-image diagnostic checkpoint; generalization not validated')
    return model,cfg


@torch.no_grad()
def predict(model,image_path,threshold=.5):
    im=Image.open(image_path).convert('RGB');w,h=im.size
    rgb=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255
    rgb=(rgb-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    ph,pw=(h+31)//32*32,(w+31)//32*32
    rgb=F.pad(rgb,(0,pw-w,0,ph-h))[None].cuda()
    output=model(images=rgb,shape=(h,w),padded_shape=(ph,pw))
    ip=output['instance'][0].sigmoid();fp=output['fragment'][0].sigmoid()
    instances=[]
    for q in torch.where(ip>=threshold)[0].tolist():
        frags=[]
        for slot in torch.where(fp[q]>=threshold)[0].tolist():
            p=output['points'][0,q,slot].cpu().numpy()*np.array([w-1,h-1])
            frags.append({'slot':slot,'probability':float(fp[q,slot]),'points_xy':p.tolist()})
        instances.append({'query':q,'probability':float(ip[q]),'fragments':frags})
    return {'image_path':str(Path(image_path).resolve()),'width':w,'height':h,'representation':model.representation,
            'coordinate_system':'original_image_pixel_xy','instances':instances,
            'warning':getattr(model,'scope_warning','Generalization not validated')}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--image',required=True)
    ap.add_argument('--out',required=True);args=ap.parse_args();torch.set_num_threads(4)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    model,cfg=load_model(args.checkpoint);result=predict(model,args.image,cfg['confidence'])
    (out/'prediction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    im=Image.open(args.image).convert('RGB');draw=ImageDraw.Draw(im)
    colors=['#ff5733','#34d5ff','#ffe23a','#bf76ff','#55ff7f','#ff79b0']
    for j,ins in enumerate(result['instances']):
        for f in ins['fragments']:
            p=to_polyline(np.asarray(f['points_xy']),cfg['representation'])
            draw.line([tuple(x) for x in p],fill=colors[j%len(colors)],width=2)
    im.save(out/'prediction.png')
    print(json.dumps({'instances':len(result['instances']),'fragments':sum(len(i['fragments']) for i in result['instances'])}))


if __name__=='__main__':main()

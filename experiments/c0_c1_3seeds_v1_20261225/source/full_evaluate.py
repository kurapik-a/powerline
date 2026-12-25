import argparse
import colorsys
import json
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from data import ROOT,LABELS,sha256
from infer import load_model,predict
from evaluate import to_polyline
from detection_metrics import score_image,aggregate
from train import dump,protected_hashes


def draw_overlay(doc,pred,path):
    im=Image.open(doc['image_path']).convert('RGB');w,h=im.size;panes=[im.copy() for _ in range(3)]
    for index,ins in enumerate(doc['instances']):
        color=tuple(int(c*255) for c in colorsys.hsv_to_rgb((index*.618)%1,.8,1))
        for frag in ins['fragments']:
            p=[tuple(v) for v in frag['polyline_xy']]
            ImageDraw.Draw(panes[0]).line(p,fill=color,width=2)
            ImageDraw.Draw(panes[2]).line(p,fill='#ffe23a',width=3)
    for index,ins in enumerate(pred['instances']):
        color=tuple(int(c*255) for c in colorsys.hsv_to_rgb((index*.618)%1,.8,1))
        for frag in ins['fragments']:
            p=[tuple(v) for v in to_polyline(np.asarray(frag['points_xy']),pred['representation'])]
            ImageDraw.Draw(panes[1]).line(p,fill=color,width=2)
            ImageDraw.Draw(panes[2]).line(p,fill='#00ddff',width=1)
    canvas=Image.new('RGB',(w*3,h+25),'#171b23')
    titles=[f"GT: {len(doc['instances'])} instances",f"Pred: {len(pred['instances'])} instances",'GT yellow / Pred cyan']
    for i,pane in enumerate(panes):canvas.paste(pane,(w*i,25));ImageDraw.Draw(canvas).text((w*i+4,6),titles[i],fill='white')
    canvas.save(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--checkpoint',default='best.pt')
    ap.add_argument('--splits',nargs='+',default=['train','val'],choices=['train','val']);ap.add_argument('--tag',default='evaluation_best')
    args=ap.parse_args();torch.set_num_threads(4)
    run=Path(args.run);out=run/args.tag;out.mkdir(exist_ok=False)
    model,cfg=load_model(run/args.checkpoint)
    before=protected_hashes();start=time.perf_counter()
    shutil.copy2(Path(__file__),out/'full_evaluate_snapshot.py')
    shutil.copy2(Path(__file__).with_name('detection_metrics.py'),out/'detection_metrics_snapshot.py')
    src=out/'source';src.mkdir()
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,src/p.name)
    shutil.copy2(ROOT/'tools/m2_representation_study.py',src/'m2_representation_study.py')
    dump(out/'source_hashes.json',{p.name:sha256(p) for p in src.glob('*.py')})
    summary={'checkpoint':args.checkpoint,'checkpoint_sha256':sha256(run/args.checkpoint),'protocol':cfg,
             'inference':'FP32 raw RGB, confidence 0.5; no label input; threshold fixed before training'}
    for split in args.splits:
        folder=out/split;folder.mkdir();overlay=folder/'overlays';overlay.mkdir()
        ids=sorted((LABELS.parent/f'{split}.txt').read_text(encoding='utf-8-sig').split());rows=[];predictions=[]
        for image_id in ids:
            doc=json.loads((LABELS/f'{image_id}.json').read_text(encoding='utf-8'));assert doc['split']==split
            pred=predict(model,doc['image_path'],cfg['confidence'])
            pred['warning']='Single-seed 64-train / 22-validation pilot; no independent test evaluation'
            predictions.append({'image_id':image_id,**pred})
            pp=[[to_polyline(np.asarray(f['points_xy']),cfg['representation']) for f in i['fragments']] for i in pred['instances']]
            gt=[[np.asarray(f['polyline_xy']) for f in i['fragments']] for i in doc['instances']]
            row=score_image(pp,gt,cfg['detection_thresholds_px'],doc['width'],doc['height']);row['image_id']=image_id
            rows.append(row)
            if split=='val':draw_overlay(doc,pred,overlay/f'{image_id}.png')
        dump(folder/'predictions.json',predictions);dump(folder/'per_image_metrics.json',rows)
        summary[split]=aggregate(rows,cfg['detection_thresholds_px']);dump(folder/'summary.json',summary[split])
        print(json.dumps({'split':split,'summary':summary[split]}),flush=True)
    assert before==protected_hashes()
    summary['protected_files_unchanged']=True;summary['elapsed_s']=time.perf_counter()-start;dump(out/'summary.json',summary)


if __name__=='__main__':main()

"""Training diagnostics only. No test labels are loaded."""
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw
from data import ROOT
from loss import assign

sys.path.insert(0, str(ROOT/'tools'))
from m2_representation_study import metrics, tessellate


def to_polyline(points, representation):
    if representation == 'polyline_16':
        return points
    return tessellate([points[3*k:3*k+4] for k in range(4)], spacing=.5)


@torch.no_grad()
def evaluate(model, samples, representation, threshold=.5, out_dir=None):
    model.eval()
    rows, fragment_rows, predictions = [], [], []
    for s in samples:
        output = model(features=s['features'], shape=s['shape'], padded_shape=s['padded_shape'])
        ip = output['instance'][0].sigmoid()
        fp = output['fragment'][0].sigmoid()
        active = torch.where(ip >= threshold)[0]
        restricted = {k: v[:, active].clone() for k,v in output.items()}
        # An inactive fragment cannot silently improve the reported geometry.
        restricted['fragment'][restricted['fragment'].sigmoid() < threshold] = -10000
        pairs = assign(restricted, s['target'], representation) if len(active) else []
        d = s['doc']; w,h = d['width'],d['height']; scale = np.array([w-1,h-1])
        nfrag = sum(len(t) for t in s['target'])
        predicted_f = int((fp[active] >= threshold).sum())
        valid = 0
        for aq,j,ids,reversals in pairs:
            q = int(active[aq])
            for f, slot in enumerate(ids):
                if float(fp[q,slot]) < threshold:
                    continue
                p = output['points'][0,q,slot].cpu().numpy()*scale
                if reversals[f]: p = p[::-1].copy()
                truth = np.asarray(d['instances'][j]['fragments'][f]['polyline_xy'])
                # Exported representation is canonical, original manual polyline may be reversed.
                if tuple(truth[-1, ::-1]) < tuple(truth[0, ::-1]): truth = truth[::-1].copy()
                m = metrics(truth, to_polyline(p, representation), spacing=1.)
                fragment_rows.append({'image_id':d['image_id'],'instance_id':d['instances'][j]['instance_id'],
                                      'fragment_id':d['instances'][j]['fragments'][f]['fragment_id'],**m})
                valid += 1
        rows.append({'image_id':d['image_id'],'gt_instances':len(s['target']), 'pred_instances':len(active),
                     'gt_fragments':nfrag,'pred_fragments':predicted_f,'matched_active_fragments':valid})
        pred_instances=[]
        for q in active.tolist():
            frags=[]
            for slot in torch.where(fp[q] >= threshold)[0].tolist():
                frags.append({'slot':slot,'probability':float(fp[q,slot]),
                              'points_xy':(output['points'][0,q,slot].cpu().numpy()*scale).tolist()})
            pred_instances.append({'query':q,'probability':float(ip[q]),'fragments':frags})
        predictions.append({'image_id':d['image_id'],'instances':pred_instances})
        if out_dir:
            original = Image.open(d['image_path']).convert('RGB')
            panes = [original.copy() for _ in range(3)]
            colors=['#ff5733','#34d5ff','#ffe23a','#bf76ff','#55ff7f','#ff79b0']
            for j,ins in enumerate(d['instances']):
                for f in ins['fragments']:
                    p = [tuple(v) for v in f['polyline_xy']]
                    ImageDraw.Draw(panes[0]).line(p,fill=colors[j%len(colors)],width=2)
                    ImageDraw.Draw(panes[2]).line(p,fill='#ffe23a',width=3)
            for j,ins in enumerate(pred_instances):
                for f in ins['fragments']:
                    p=[tuple(v) for v in to_polyline(np.asarray(f['points_xy']),representation)]
                    ImageDraw.Draw(panes[1]).line(p,fill=colors[j%len(colors)],width=2)
                    ImageDraw.Draw(panes[2]).line(p,fill='#00ddff',width=1)
            canvas=Image.new('RGB',(w*3,h+30),'#15191f')
            for i,(pane,title) in enumerate(zip(panes,['Manual reference','Prediction (confidence >= 0.5)','Overlay: yellow reference / cyan prediction'])):
                canvas.paste(pane,(i*w,30)); ImageDraw.Draw(canvas).text((i*w+5,8),title,fill='white')
            canvas.save(out_dir/f'{d["image_id"]}.png')
    mean = float(np.mean([r['mean_px'] for r in fragment_rows])) if fragment_rows else None
    max_endpoint = max([r['endpoint_px'] for r in fragment_rows], default=None)
    exact = all(r['gt_instances']==r['pred_instances'] and r['gt_fragments']==r['pred_fragments'] and
                r['gt_fragments']==r['matched_active_fragments'] for r in rows)
    return {'images':rows, 'fragments':fragment_rows, 'predictions':predictions,
            'matched_fragment_mean_px':mean,'max_fragment_endpoint_px':max_endpoint,'counts_exact':exact}

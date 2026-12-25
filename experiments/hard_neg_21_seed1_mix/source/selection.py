"""Validation detection uses precisely the same raw-RGB inference and metric as final evaluation."""
import numpy as np
import torch
from infer import predict
from evaluate import to_polyline
from detection_metrics import score_image,aggregate


def selection_key(detection,val_loss):
    return (detection['detection']['4']['instance']['f1'],
            detection['detection']['8']['instance']['f1'],-val_loss)


@torch.no_grad()
def validation_detection(model,samples,cfg):
    model.eval();rows=[];predictions=[]
    for s in samples:
        doc=s['doc'];assert doc['split']=='val'
        pred=predict(model,doc['image_path'],cfg['confidence'])
        predictions.append({'image_id':doc['image_id'],**pred})
        pp=[[to_polyline(np.asarray(f['points_xy']),cfg['representation']) for f in i['fragments']] for i in pred['instances']]
        gt=[[np.asarray(f['polyline_xy']) for f in i['fragments']] for i in doc['instances']]
        r=score_image(pp,gt,cfg['detection_thresholds_px'],doc['width'],doc['height']);r['image_id']=doc['image_id'];rows.append(r)
    return {'summary':aggregate(rows,cfg['detection_thresholds_px']),'images':rows,'predictions':predictions}

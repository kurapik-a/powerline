"""Non-destructive train-only transforms; no clipping/cropping of curve geometry."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF


def parameters(cfg,seed,epoch,index):
    rng=np.random.default_rng(seed+epoch*1000003+index)
    flip=bool(rng.random()<cfg['horizontal_flip_probability'])
    photo=bool(rng.random()<cfg['photometric_probability'])
    p={'horizontal_flip':flip,'photometric':photo}
    for key in ['brightness','contrast','saturation','gamma']:
        p[key]=float(rng.uniform(*cfg[key])) if photo else 1.
    return p


def augment_sample(sample,p):
    if sample['doc']['split']!='train':raise ValueError('Validation/test augmentation forbidden')
    h,w=sample['shape'];ph,pw=sample['padded_shape']
    mean=torch.tensor([.485,.456,.406])[:,None,None]
    std=torch.tensor([.229,.224,.225])[:,None,None]
    rgb=(sample['image'][0,:,:h,:w]*std+mean).clamp(0,1)
    targets=[x.clone() for x in sample['target']]
    if p['horizontal_flip']:
        rgb=rgb.flip(-1)
        for t in targets:t[...,0]=1-t[...,0]
    if p['photometric']:
        rgb=TF.adjust_brightness(rgb,p['brightness'])
        rgb=TF.adjust_contrast(rgb,p['contrast'])
        rgb=TF.adjust_saturation(rgb,p['saturation'])
        rgb=TF.adjust_gamma(rgb,p['gamma'])
    image=F.pad((rgb-mean)/std,(0,pw-w,0,ph-h))[None]
    # Original doc is retained only as provenance; training consumes transformed target.
    return {**sample,'image':image,'target':targets,'augmentation':p}

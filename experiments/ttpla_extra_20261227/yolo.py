"""TTPLA adapter for upstream dbolya/yolact ResNet50."""
import sys,torch,torch.nn.functional as F
from pathlib import Path
M=Path(__file__).resolve().parent
Y=M/'vendor/yolact-master'
sys.path.insert(0,str(Y))
from data.config import cfg,set_cfg,MEANS,STD
set_cfg('yolact_resnet50_config')
cfg.num_classes=2
cfg.dataset.class_names=('cable',)
cfg.max_size=384
cfg.nms_conf_thresh=.05
from yolact import Yolact
from layers.box_utils import crop
from layers.modules import MultiBoxLoss
def build():
    m=Yolact()
    state=torch.load(M/'weights/yolact.pth',weights_only=True,map_location='cpu')
    for k in list(state):
        if (k.startswith('backbone.layer') and not k.startswith('backbone.layers')) or (k.startswith('fpn.downsample_layers.') and int(k.split('.')[2])>=cfg.fpn.num_downsample) or 'conf_layer' in k or 'semantic_seg_conv' in k:del state[k]
    err=m.load_state_dict(state,strict=False)
    assert all('conf_layer' in k or 'semantic_seg_conv' in k for k in err.missing_keys) and not err.unexpected_keys,err
    m.detect.use_fast_nms=True
    return m
def prep(x):
    return (x*255-x.new_tensor(MEANS[::-1])[None,:,None,None])/x.new_tensor(STD[::-1])[None,:,None,None]
def loss_fn():return MultiBoxLoss(2,cfg.positive_iou_threshold,cfg.negative_iou_threshold,cfg.ohem_negpos_ratio)
def loss(model,x,targets,fn):
    p=model(prep(x))
    gt=[torch.cat([t['boxes']/384,(t['labels'][:,None]-1).float()],1) for t in targets]
    mask=[t['masks'].float() for t in targets]
    return fn(model,p,gt,mask,[0]*len(mask))
def infer(model,x):
    # Retain soft probabilities before upstream postprocess thresholds masks.
    d=model(prep(x))[0]['detection']
    if d is None:return None
    boxes=d['box'].clamp(0,1)
    masks=crop(torch.sigmoid(d['proto'] @ d['mask'].t()),boxes)
    masks=F.interpolate(masks.permute(2,0,1)[None],x.shape[-2:],mode='bilinear',align_corners=False)[0]
    h,w=x.shape[-2:]
    return boxes*x.new_tensor([w,h,w,h]),d['score'],masks


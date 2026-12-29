import os,sys,time,random,json,hashlib,math
from pathlib import Path
M=Path(__file__).resolve().parent
E=M.parent
P=E/'p0_transfer_20261226'
C=P/'ttcache'
W=M/'weights'
sys.path[:0]=[str(M/'vendor'),str(C/'vendor'),str(P)]
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,torchvision,numpy as np,cv2
import torch.nn.functional as F
import ttdata
torch.set_num_threads(1)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
tt=ttdata.index()
tf=read(P/'ttmanifest.json')
for sp in tt:assert [a['key'] for a in tt[sp]]==[a['key'] for a in tf[sp]]
hashes={s:{r['sha'] for r in rows} for s,rows in tf.items()}
assert [len(hashes[s]) for s in ('train','val','test')]==[903,109,220]
assert len(set.union(*hashes.values()))==1232
def seed():
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
def plan():
    rng=np.random.default_rng(0)
    seq=[]
    for ep in range(2):
        for i in rng.permutation(905):
            r=tt['train'][i]
            a=np.load(C/(r['key']+'.npy'),mmap_mode='r')
            for _ in range(3 if rng.random()<.8 else 1):
                y,x=rng.integers([0,0],[103,481])
                if a[y:y+384,x:x+384,5].any():break
            seq.append([int(i),int(y),int(x),bool(rng.random()<.5),bool(rng.random()<.5)])
    return seq
def sample(spec,instance):
    i,y,x,h,v=spec;r=tt['train'][i]
    crop=np.load(C/(r['key']+'.npy'),mmap_mode='r')[y:y+384,x:x+384]
    view=(slice(None,None,-1 if v else 1),slice(None,None,-1 if h else 1))
    a=crop[view].copy()
    if not instance:return a,None
    masks=[];boxes=[]
    for c,p in zip(r['annotations']['category_id'],r['annotations']['segmentation']):
        if c!=1 or len(p)<6:continue
        poly=np.rint(np.array(p).reshape(-1,2)*.225).astype(np.int32)
        m=cv2.fillPoly(np.zeros((486,864),np.uint8),[poly],1)[y:y+384,x:x+384][view].copy()
        xx,yy,w,h0=cv2.boundingRect(m)
        if w*h0:
            masks.append(m);boxes.append([xx,yy,xx+w,yy+h0])
    assert np.array_equal(a[:,:,3],np.maximum.reduce(masks) if masks else np.zeros((384,384),np.uint8))
    return a,dict(boxes=torch.tensor(boxes,dtype=torch.float32,device='cuda').reshape(-1,4),
                  labels=torch.ones(len(boxes),dtype=torch.long,device='cuda'),
                  masks=torch.as_tensor(np.asarray(masks,dtype=np.uint8).reshape(-1,384,384),device='cuda'))
def init(name):
    return torch.load(W/name,map_location='cpu',weights_only=True)
def make(arm):
    if arm=='mask':
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        from torchvision.ops.misc import FrozenBatchNorm2d
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.models.detection.mask_rcnn import MaskRCNN
        bb=resnet_fpn_backbone(backbone_name='resnet50',weights=None,norm_layer=FrozenBatchNorm2d,trainable_layers=3)
        m=MaskRCNN(bb,num_classes=2,min_size=384,max_size=864,box_score_thresh=.05)
        state=init('maskrcnn.pth')
        for k in list(state):
            if 'box_predictor.' in k or 'mask_fcn_logits' in k:del state[k]
        err=m.load_state_dict(state,strict=False)
        assert len(err.missing_keys)==6 and not err.unexpected_keys,err
        for layer in m.modules():
            if isinstance(layer,FrozenBatchNorm2d):layer.eps=0.
        return m
    if arm=='seg':
        from transformers import SegformerConfig,SegformerForSemanticSegmentation
        m=SegformerForSemanticSegmentation(SegformerConfig.from_json_file(str(W/'config.json')))
        err=m.load_state_dict(init('seg.bin'),strict=False)
        assert not err.missing_keys and not err.unexpected_keys,err
        m.decode_head.classifier=torch.nn.Conv2d(256,1,1)
        return m
    from yolo import build
    return build()
def seglogits(model,x):
    mu=x.new_tensor([.485,.456,.406])[None,:,None,None]
    sd=x.new_tensor([.229,.224,.225])[None,:,None,None]
    z=model((x-mu)/sd).logits
    return F.interpolate(z,x.shape[-2:],mode='bilinear',align_corners=False)
def train(arm):
    seed()
    d=M/arm;d.mkdir(exist_ok=True)
    assert not (d/'final.pt').exists()
    if not (M/'plan.json').exists():write(M/'plan.json',plan())
    seq=read(M/'plan.json')
    model=make(arm).cuda().train()
    encoder=model.segformer if arm=='seg' else model.backbone
    ids={id(p) for p in encoder.parameters()}
    sets=[[p for p in model.parameters() if p.requires_grad and (id(p) in ids)==q] for q in (True,False)]
    rates=(5e-5,5e-4) if arm=='seg' else (2e-5,2e-4)
    opt=torch.optim.AdamW([{'params':p} for p in sets],weight_decay=.01)
    jit=torch.Generator(device='cuda').manual_seed(0)
    t0=time.time()
    if arm=='yolact':
        import yolo
        loss_fn=yolo.loss_fn()
    with (d/'train.jsonl').open('w') as log:
        for step in range(362):
            data,targets=zip(*(sample(t,arm!='seg') for t in seq[step*5:step*5+5]))
            u=torch.from_numpy(np.stack(data)).cuda().permute(0,3,1,2).float()
            def uniform(a,b):return torch.empty(5,1,1,1,device='cuda').uniform_(a,b,generator=jit)
            x=((u[:,:3]/255-.5)*uniform(.8,1.2)+.5+uniform(-.09,.09)).clamp(0,1)
            mult=min(1,(step+1)/20)*(.15+.85*(1+math.cos(math.pi*step/362))/2)
            for g,r in zip(opt.param_groups,rates):g['lr']=r*mult
            opt.zero_grad(set_to_none=True)
            if arm=='mask':
                terms=model(list(x),list(targets))
            elif arm=='seg':
                with torch.autocast('cuda',dtype=torch.bfloat16):z=seglogits(model,x)
                z=z.float();p=z.sigmoid()
                sk=u[:,5:6];v=1-u[:,4:5]
                t=torch.maximum(torch.maximum(sk,.65*u[:,3:4]),.32*F.max_pool2d(sk,3,1,1))
                terms={'bce':(F.binary_cross_entropy_with_logits(z,t,reduction='none')*(1+3*t)*v).sum()/v.sum().clamp_min(1),
                       'dice':.35*(1-(2*(p*t*v).sum()+1)/(((p+t)*v).sum()+1))}
            else:terms=yolo.loss(model,x,targets,loss_fn)
            loss=sum(terms.values())
            assert torch.isfinite(loss),terms
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            row=dict(step=step+1,loss=float(loss.detach()),skip=False,secs=round(time.time()-t0,2),terms={k:float(z.detach()) for k,z in terms.items()})
            print(json.dumps(row),file=log,flush=True)
            if step%50==0 or step==361:print(arm,row,flush=True)
    torch.save(model.state_dict(),d/'final.pt')
    write(d/'train.json',dict(arm=arm,seed=0,rates=rates,steps=362,skips=0,seconds=row['secs'],params=sum(p.numel() for p in model.parameters()),weight=sha(d/'final.pt'),plan=sha(M/'plan.json'),source=sha(Path(__file__))))
if __name__=='__main__':train(sys.argv[1])


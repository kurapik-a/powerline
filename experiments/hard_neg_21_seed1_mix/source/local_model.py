"""Dense full-resolution evidence; no whole-wire query, control points or line prior."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from data import ROOT


def conv(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(8,cout),nn.SiLU())


class LocalDetector(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__();self.backbone=resnet18(weights=None)
        if pretrained:
            self.backbone.load_state_dict(torch.load(ROOT/'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth',weights_only=True))
        self.backbone.fc=nn.Identity()
        self.lateral=nn.ModuleList([nn.Conv2d(c,48,1) for c in [64,64,128,256,512]])
        self.refine=nn.ModuleList([conv(48,48) for _ in range(4)])
        self.raw=conv(3,16);self.fuse=nn.Sequential(conv(64,32),conv(32,32))
        self.head=nn.Conv2d(32,13,1)
        nn.init.normal_(self.head.weight,std=.01);nn.init.zeros_(self.head.bias)
        with torch.no_grad():self.head.bias[0]=-2.;self.head.bias[1]=1.

    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self

    def forward(self,rgb):
        b=self.backbone;c1=b.relu(b.bn1(b.conv1(rgb)));c2=b.layer1(b.maxpool(c1))
        c3=b.layer2(c2);c4=b.layer3(c3);c5=b.layer4(c4)
        features=[c1,c2,c3,c4,c5];z=self.lateral[-1](c5)
        for i in range(3,-1,-1):
            z=self.refine[i](F.interpolate(z,size=features[i].shape[-2:],mode='bilinear',align_corners=False)+self.lateral[i](features[i]))
        z=F.interpolate(z,size=rgb.shape[-2:],mode='bilinear',align_corners=False)
        out=self.head(self.fuse(torch.cat([z,self.raw(rgb)],1)))
        return {'heat':out[:,:1],'direction':out[:,1:3],'offset':out[:,3:5],'embedding':out[:,5:]}


def batch_tensors(patches,device='cuda'):
    import numpy as np
    rgb=torch.from_numpy(np.stack([p['rgb'] for p in patches])).to(device).permute(0,3,1,2).float()/255
    mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None];std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
    target={k:torch.from_numpy(np.stack([p[k] for p in patches])).to(device) for k in ['heat','direction','offset','ids','valid']}
    return (rgb-mean)/std,target


def local_loss(output,t):
    h=t['heat'].float()[:,None];valid=t['valid'].float()[:,None]
    p=output['heat'].float().sigmoid()
    bce=(F.binary_cross_entropy_with_logits(output['heat'].float(),h,reduction='none')*(1+15*h)*valid).sum()/valid.sum().clamp_min(1)
    dice=1-(2*(p*h*valid).sum()+1)/((p*valid).sum()+(h*valid).sum()+1)
    weight=h*(h>.1)*valid
    direction=(1-(F.normalize(output['direction'].float(),dim=1)*t['direction'].float()).sum(1,keepdim=True))
    direction=(direction*weight).sum()/weight.sum().clamp_min(1)
    offset=(F.smooth_l1_loss(output['offset'].float(),t['offset'].float(),reduction='none',beta=.1)*weight).sum()/(2*weight.sum()).clamp_min(1)
    pull=output['embedding'].sum()*0;push=pull;groups=0
    for bi in range(len(h)):
        ids=t['ids'][bi].long();mask=ids>0;mask &= t['valid'][bi].bool()
        means=[]
        for label in ids[mask].unique():
            ys,xs=torch.where(mask&(ids==label))
            if len(ys)>64:
                ix=torch.randperm(len(ys),device=ys.device)[:64];ys,xs=ys[ix],xs[ix]
            if len(ys)<2:continue
            values=output['embedding'][bi,:,ys,xs].float().T;center=values.mean(0)
            means.append(center);pull=pull+(values-center).square().mean();groups+=1
        if len(means)>1:
            means=torch.stack(means);d=torch.pdist(means)
            push=push+F.relu(1.5-d).square().mean()
    pull=pull/max(1,groups);push=push/max(1,len(h))
    loss=bce+dice+.3*direction+offset+.1*(pull+push)
    return loss,{k:float(v.detach()) for k,v in [('loss',loss),('bce',bce),('dice',dice),('direction',direction),('offset',offset),('pull',pull),('push',push)]}


@torch.no_grad()
def predict_maps(model,image):
    import numpy as np
    device=next(model.parameters()).device
    h,w=image.shape[:2];x=torch.from_numpy(np.asarray(image).copy()).to(device).permute(2,0,1)[None].float()/255
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    x=F.pad(x,(0,(-w)%32,0,(-h)%32));model.eval();o=model(x)
    return {k:(v[0,:,:h,:w].sigmoid() if k=='heat' else v[0,:,:h,:w]).float().cpu().numpy() for k,v in o.items()}

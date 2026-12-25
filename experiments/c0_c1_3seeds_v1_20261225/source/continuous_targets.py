"""Offline continuous weak targets. No model imports, training or B0 cache writes."""
from pathlib import Path
import csv
import hashlib
import numpy as np
from PIL import Image


def heatmap(paths, height, width, sigma=1.25):
    """Exact distance to finite segments at integer pixel centers, cast to float16."""
    if sigma <= 0:
        raise ValueError('sigma must be positive')
    if not paths:
        return np.zeros((height,width),np.float16)
    a=np.concatenate([p[:-1] if len(p)>1 else p for p in paths])
    b=np.concatenate([p[1:] if len(p)>1 else p for p in paths])
    # Subdivide unusually long intervals. No joins between paths.
    n=np.maximum(1,np.ceil(np.max(abs(b-a),axis=1)/2).astype(int))
    if n.max()>1:
        step=np.repeat((b-a)/n[:,None],n,axis=0)
        k=np.arange(n.sum())-np.repeat(n.cumsum()-n,n)
        a=np.repeat(a,n,axis=0)+step*k[:,None]
        b=a+step
    # Beyond 6 sigma the Gaussian rounds to zero in float16.
    pad=int(np.ceil(6*sigma+1.5))
    w=width+2*pad
    cost=np.full((height+2*pad,w),np.inf,dtype=np.float64)
    yy,xx=np.mgrid[-pad:pad+1,-pad:pad+1].reshape(2,-1)
    offsets=(yy*w+xx).astype(np.int64)
    for start in range(0,len(a),384):
        s=a[start:start+384];e=b[start:start+384]
        ix,iy=np.rint((s+e)*.5).astype(np.int64).T
        dx,dy=(e-s).T[:,:,None]
        x=xx+(ix-s[:,0])[:,None];y=yy+(iy-s[:,1])[:,None]
        t=np.clip((x*dx+y*dy)/np.maximum(dx*dx+dy*dy,1e-20),0,1)
        dsq=(x-t*dx)**2+(y-t*dy)**2
        idx=((iy+pad)*w+ix+pad)[:,None]+offsets
        np.minimum.at(cost.ravel(),idx,dsq)
    return np.exp(cost[pad:-pad,pad:-pad]*(-.5/sigma**2)).astype(np.float16)


def checked_bytes(path,expected):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('Source changed: '+str(path))
    return data


class ContinuousWeakStore:
    """Pass to fullmask_run.run as weakstore, in a new experiment directory only."""
    def __init__(self,folder,ignore_shared=True):
        self.folder=Path(folder)
        with (self.folder/'supervision.csv').open(encoding='utf-8-sig') as f:
            records=list(csv.DictReader(f))
        self.records={r['image']:r for r in records}
        if len(self.records)!=len(records) or any(r['split']!='train' for r in records):
            raise ValueError('Expected unique train labels')
        self.ignore={}
        if ignore_shared:
            with (self.folder/'shared_summary.csv').open(encoding='utf-8-sig') as f:
                self.ignore={r['image']:r['ignore_sha'] for r in csv.DictReader(f) if r['ignore_sha']}
            if not self.ignore.keys()<=self.records.keys():
                raise ValueError('Unknown training label')

    def get(self,row):
        i=row['image_id']
        r=self.records[i]
        if row['mask_sha256']!=r['mask_sha'] or row['image_sha256']!=r['image_sha']:
            raise ValueError('Frozen input mismatch')
        from io import BytesIO
        image=checked_bytes(row['image_path'],r['image_sha'])
        rgb=np.array(Image.open(BytesIO(image)).convert('RGB'))
        data=checked_bytes(self.folder/'weak_targets'/(i+'.npz'),r['target_sha'])
        with np.load(BytesIO(data),allow_pickle=False) as z:
            heat=z['heat'];valid=z['valid']
        if heat.shape!=rgb.shape[:2] or valid.shape!=heat.shape:
            raise ValueError('Inconsistent target dimensions')
        if i in self.ignore:
            mask=checked_bytes(self.folder/'ignore_shared'/(i+'.png'),self.ignore[i])
            ignore=np.array(Image.open(BytesIO(mask)))
            if ignore.shape!=valid.shape or ignore.max()>1:
                raise ValueError('Invalid exclusion map')
            valid[ignore>0]=0
        return dict(rgb=rgb,heat=heat,valid=valid)

    def patch(self,row,rng):
        # Match B0-Full crops. Do not center positive crops on excluded regions.
        t=self.get(row);h,w=t['heat'].shape
        positive=t['heat']>.8
        if row['image_id'] in self.ignore:
            positive &= t['valid']>0
        ys,xs=np.where(positive)
        if len(xs) and rng.random()<.75:
            k=int(rng.integers(len(xs)))
            x=int(np.clip(xs[k]-128+rng.integers(-64,65),0,max(0,w-256)))
            y=int(np.clip(ys[k]-128+rng.integers(-64,65),0,max(0,h-256)))
        else:
            x=int(rng.integers(max(1,w-256+1)));y=int(rng.integers(max(1,h-256+1)))
        result={}
        for key,a in t.items():
            roi=a[y:y+256,x:x+256]
            canvas=np.zeros((256,256)+a.shape[2:],a.dtype)
            canvas[:roi.shape[0],:roi.shape[1]]=roi
            result[key]=canvas
        return dict(result,crop=[x,y,min(256,w-x),min(256,h-y)])

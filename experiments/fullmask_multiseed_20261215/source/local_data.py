"""Read-only local supervision from frozen visible manual polylines."""
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from data import ROOT, LABELS, sha256, resolve_project_path


def sample_line(points, spacing=.5):
    p = np.asarray(points, np.float64)
    delta = np.diff(p, axis=0); length = np.linalg.norm(delta, axis=1)
    good = length > 1e-8
    a, delta, length = p[:-1][good], delta[good], length[good]
    if not len(length):
        raise ValueError('Degenerate visible polyline')
    cum = np.r_[0., np.cumsum(length)]
    s = np.linspace(0., cum[-1], max(2, int(np.ceil(cum[-1]/spacing))+1))
    k = np.minimum(np.searchsorted(cum, s, side='right')-1, len(length)-1)
    xy = a[k] + delta[k]*((s-cum[k])/length[k])[:, None]
    tangent = delta[k]/length[k, None]
    return xy.astype(np.float32), tangent.astype(np.float32)


def build_target(doc):
    h,w=doc['height'],doc['width']; points=[]; tangents=[]; labels=[]
    occupied=np.zeros((h,w),np.int16); collision=np.zeros((h,w),np.uint8)
    for i,ins in enumerate(doc['instances'],1):
        for f in ins['fragments']:
            xy,t=sample_line(f['polyline_xy'])
            points.append(xy);tangents.append(t);labels.extend([i]*len(xy))
            q=np.rint(xy).astype(int);q[:,0]=q[:,0].clip(0,w-1);q[:,1]=q[:,1].clip(0,h-1)
            existing=occupied[q[:,1],q[:,0]]
            collision[q[:,1],q[:,0]] |= ((existing!=0)&(existing!=i)).astype(np.uint8)
            occupied[q[:,1],q[:,0]]=i
    if not points:
        return {'heat':np.zeros((h,w),np.float16),'direction':np.zeros((2,h,w),np.float16),
                'offset':np.zeros((2,h,w),np.float16),'ids':np.zeros((h,w),np.int16),
                'valid':np.ones((h,w),np.uint8)}
    points=np.concatenate(points);tangents=np.concatenate(tangents);labels=np.asarray(labels,np.int16)
    yy,xx=np.mgrid[:h,:w];grid=np.stack([xx,yy],-1).reshape(-1,2)
    dist,index=cKDTree(points).query(grid,workers=1)
    offset=(points[index]-grid).reshape(h,w,2)
    t=tangents[index].reshape(h,w,2)
    direction=np.stack([t[...,0]**2-t[...,1]**2,2*t[...,0]*t[...,1]])
    heat=np.exp(-.5*(dist/1.25)**2).reshape(h,w)
    ids=labels[index].reshape(h,w);ids[dist.reshape(h,w)>1.1]=0
    valid=1-cv2.dilate(collision,np.ones((3,3),np.uint8))
    return {'heat':heat.astype(np.float16),'direction':direction.astype(np.float16),
            'offset':np.moveaxis((offset/4).clip(-1,1),-1,0).astype(np.float16),
            'ids':ids,'valid':valid}


def load_documents():
    result={};manifest=[]
    for split,n in [('train',64),('val',22)]:
        ids=sorted((LABELS.parent/f'{split}.txt').read_text(encoding='utf-8-sig').split())
        assert len(set(ids))==len(ids)==n
        result[split]=[]
        for image_id in ids:
            path=LABELS/f'{image_id}.json';d=json.loads(path.read_text(encoding='utf-8'))
            d['image_path']=str(resolve_project_path(d['image_path']))
            if 'mask_path' in d:d['mask_path']=str(resolve_project_path(d['mask_path']))
            assert d['split']==split and d['all_target_instances_confirmed_by_annotator']
            if d['unknown_or_ignored_regions']:
                raise ValueError('Region masking needs explicit support')
            result[split].append(d)
            manifest.append({'image_id':image_id,'split':split,'label_sha256':sha256(path),
                             'image_sha256':sha256(d['image_path']),'shape':[d['height'],d['width']],
                             'instances':len(d['instances']),'fragments':sum(len(i['fragments']) for i in d['instances'])})
    assert set(d['image_id'] for d in result['train']).isdisjoint(d['image_id'] for d in result['val'])
    return result,manifest


class LocalStore:
    def __init__(self, documents, cache_dir):
        self.documents=documents;self.cache=Path(cache_dir);self.cache.mkdir(parents=True,exist_ok=True)
        self.memory={}

    def get(self,doc):
        key=doc['image_id']
        if key not in self.memory:
            fingerprint=hashlib.sha256((json.dumps(doc,sort_keys=True)+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()[:16]
            path=self.cache/f'{key}_{fingerprint}.npz'
            if path.exists():
                with np.load(path) as data:target={k:data[k] for k in data.files}
            else:
                target=build_target(doc);np.savez_compressed(path,**target)
            target['rgb']=np.array(Image.open(doc['image_path']).convert('RGB'))
            self.memory[key]=target
        return self.memory[key]

    def patch(self,doc,rng,size=256,fixed=False):
        t=self.get(doc);h,w=t['heat'].shape
        if fixed or (doc['instances'] and rng.random()<.75):
            ys,xs=np.nonzero(t['ids'])
            if len(xs):
                j=int(rng.integers(len(xs)));cx,cy=int(xs[j]),int(ys[j])
                x=int(np.clip(cx-size//2+rng.integers(-size//4,size//4+1),0,max(0,w-size)))
                y=int(np.clip(cy-size//2+rng.integers(-size//4,size//4+1),0,max(0,h-size)))
            else:x=y=0
        else:
            x=int(rng.integers(max(1,w-size+1)));y=int(rng.integers(max(1,h-size+1)))
        out={}
        for key,value in t.items():
            if key=='rgb':
                canvas=np.zeros((size,size,3),np.uint8);s=value[y:y+size,x:x+size];canvas[:s.shape[0],:s.shape[1]]=s
                out[key]=canvas
            else:
                shape=(*value.shape[:-2],size,size);canvas=np.zeros(shape,value.dtype)
                s=value[...,y:y+size,x:x+size];canvas[...,:s.shape[-2],:s.shape[-1]]=s
                out[key]=canvas
        out['crop']=[x,y,min(size,w-x),min(size,h-y)]
        return out

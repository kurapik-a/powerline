from wire_diagnose import root,exp,out,dest,verify,read,rows,sha,write,np,inputs,segdist
import sys
from pathlib import Path
from scipy.ndimage import convolve
from skimage.morphology import skeletonize
from PIL import Image
import cv2
sys.path.insert(0,str(root/'PowerLine-Curve-Detection'))
from continuous_targets import heatmap,ContinuousWeakStore

def test():
    cases=[[],[np.array([[.5,2.]])],[np.array([[0.,0.],[13.7,18.4]])],
           [np.array([[2.5,3.],[6.5,3.]]),np.array([[11.5,3.],[16.,3.]])],
           [np.array([[.25,0.],[.25,0.],[0.,19.]]),np.array([[19.,0.],[0.,19.]])]]
    for paths in cases:
        heat=heatmap(paths,20,20)
        if paths:
            truth=segdist(paths,np.indices((20,20))[::-1].reshape(2,-1).T)
            expect=np.exp(-.5*(truth/1.25)**2).astype(np.float16).reshape(20,20)
            assert np.array_equal(heat,expect)
        else:assert not heat.any()
    print('synthetic tests passed',flush=True)

def build():
    test();verify()
    orig,_=inputs()
    pool={x['image_id']:x for x in read(out/'pool.json')}
    release=rows(dest/'release.csv')
    assert [x['image'] for x in release]==[x['image'] for x in orig]
    cache=dest/'weak_targets'
    cache.mkdir(exist_ok=True)
    result=[]
    for r in release:
        i=r['image'];x=pool[i];vec=dest/'centerlines'/(i+'.json')
        assert r['split']=='train' and sha(vec)==r['vector_sha']
        assert sha(root/r['input'])==x['mask_sha256']==r['sha']
        doc=read(vec)
        assert doc['image_id']==i and doc['split']=='train' and doc['version']=='continuous_v2'
        # Reuse the exact frozen B0 junction exclusion only. Heat never uses a skeleton.
        valid=np.load(exp/'fullmask_reviewed_v1/weak_targets'/(i+'_valid.npy'),allow_pickle=False)
        sk=skeletonize(np.array(Image.open(root/r['input']))==1)
        deg=convolve(sk.astype(np.int16),np.ones((3,3),np.int16))-sk
        assert np.array_equal(valid,1-cv2.dilate(((deg>2)&sk).astype(np.uint8),np.ones((3,3),np.uint8)))
        file=cache/(i+'.npz')
        if not file.exists():
            paths=[np.array(p['xy'],float) for p in doc['paths']]
            heat=heatmap(paths,doc['height'],doc['width'])
            assert heat.shape==valid.shape and np.isfinite(heat).all() and 0<=heat.min()<=heat.max()<=1
            assert (not heat.any())==x['empty']
            with file.open('xb') as f:np.savez_compressed(f,heat=heat,valid=valid)
        else:
            raise FileExistsError(file)
        result.append(dict(image=i,split='train',status='auto_suggested',image_sha=x['image_sha256'],
            mask_sha=r['sha'],vector_sha=r['vector_sha'],target_sha=sha(file),pending=r['pending'],
            max_heat=float(heat.max()),positive_pixels=int((heat>.8).sum()),ignored=int((valid==0).sum())))
        if len(result)%250==0:print(len(result),flush=True)
    write(dest/'supervision.csv',result)

def check():
    store=ContinuousWeakStore(dest)
    rng=np.random.default_rng(20261220)
    count=0
    for r in read(out/'pool.json'):
        t=store.get(r);p=store.patch(r,rng);x,y,w,h=p['crop']
        for key,a in t.items():
            assert p[key].shape[:2]==(256,256)
            assert np.array_equal(p[key][:h,:w],a[y:y+h,x:x+w])
            assert not p[key][h:].any() and not p[key][:,w:].any()
        assert t['heat'].dtype==np.float16 and t['valid'].dtype==np.uint8
        assert bool(t['heat'].any())!=r['empty']
        count+=1
    print('checked',count,flush=True)

if __name__=='__main__':
    if '--check' not in sys.argv:build()
    check()

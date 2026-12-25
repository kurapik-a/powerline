"""Small subpixel corrections supported by a consistent image ridge."""
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter1d
from wire_variants import candidate,allowed,metrics,report
from wire_diagnose import inputs,reference,load,dest,write,voc

def guide(q,gray,l,r):
    # Sample a normal profile on each side. Use paired contrast to avoid
    # following single scene edges or snapping to a stronger adjacent wire.
    n=len(q)
    t=np.arange(n)
    tangent=q[np.minimum(t+7,n-1)]-q[np.maximum(t-7,0)]
    normal=tangent[:,::-1]*[-1,1]/np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-6)
    offsets=np.arange(-5,5.01,.5)
    xy=q[:,None,:]+normal[:,None,:]*offsets[None,:,None]
    samples=map_coordinates(gray,[xy[:,:,1],xy[:,:,0]],order=1,mode='nearest')
    def avg(v,sigma=4):return gaussian_filter1d(v,sigma,axis=0,mode='nearest')
    profile=avg(samples,3)
    # Evaluate contrast against both flanks at two widths.
    middles=np.arange(6,15)
    m=profile[:,middles]
    scores=[]
    for gap in (3,6):
        a=m-profile[:,middles-gap];b=m-profile[:,middles+gap]
        s=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
        scores.append(s)
    pair=np.stack(scores,axis=1)
    # Hold polarity and scale constant over a local neighborhood.
    support=avg(pair,6)
    scale=np.argmax(np.max(abs(support),axis=2),axis=1)
    signed=support[t,scale]
    best=np.argmax(abs(signed),axis=1)
    mag=abs(signed[t,best])
    v=signed*np.sign(signed[t,best,None])
    weights=np.maximum(v-.4*mag[:,None],0)**2
    mu=weights@offsets[middles]/np.maximum(weights.sum(1),1e-5)
    conf=np.clip((mag-4)/10,0,1)*np.clip((2.-abs(mu))/.75,0,1)
    conf*=np.clip((np.minimum(t,n-1-t)-4)/10,0,1)
    conf*=np.all((xy>=0)&(xy<np.array(gray.shape[::-1])-1),axis=(1,2))
    shift=avg(np.clip(mu,-1,1)*conf,6)
    shift*=np.clip(np.minimum(t,n-1-t)/10,0,1)
    return shift[:,None]*normal

def guided(p,q,delta,gain):
    s=(q+delta*gain).round(3)
    if not allowed(q,s):return q
    return s

def gray_image(i):
    with Image.open(voc/'JPEGImages'/(i+'.jpg')) as img:
        return np.asarray(img.convert('L'),dtype=np.float32)

def make(doc,parts,old,gains):
    gray=gray_image(doc['image_id'])
    assert gray.shape==(doc['height'],doc['width'])
    results=[[] for _ in gains]
    for p,(_,l,r) in zip(old,parts):
        q=candidate(p,l,r,doc['width'],doc['height'])
        if len(p)<26 or np.array_equal(p,q):
            for a in results:a.append(q)
            continue
        delta=guide(q,gray,l,r)
        for a,g in zip(results,gains):
            z=guided(p,q,delta,g)
            a.append(np.clip(z,[0,0],[doc['width']-1,doc['height']-1]))
    return results

if __name__=='__main__':
    release,fine=inputs()
    records=[]
    for r in release:
        i=r['image']
        if i not in fine:continue
        ref=reference(fine[i])
        if ref is None:continue
        doc,parts,old,first=load(r)
        gains=[0,.25,.5,.75,1]
        opts=make(doc,parts,old,gains)
        for name,paths in [('raw',old),*zip(gains,opts)]:
            records.append(dict(image=i,method=name,**metrics(paths,ref)))
    write(dest/'ridge.csv',records)
    report(records)

from guard import *
from policy import proposals,propose_free,compatible,choose
from texture import texture,make_rgb
import cv2

def contexts(ps,cand,base,rgb):
    curves=proposals(cand[-1])
    opts=propose_free(cand,base,'none',curves)
    return {e:curves[e] for e in opts if texture(rgb,*e,cand[-1])[2]<8.}

def ridge(rgb,contexts):
    if not contexts:return []
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask=np.zeros(gray.shape,np.uint8)
    for z in contexts.values():
        for p in z[:2]:cv2.circle(mask,tuple(np.rint(p).astype(int)),65,1,-1)
    x0,y0,w,h=cv2.boundingRect(mask)
    gray=gray[y0:y0+h,x0:x0+w]
    mask=mask[y0:y0+h,x0:x0+w]
    yy,xx=np.mgrid[:h,:w].astype('float32')
    lines=[]
    for ang in np.arange(0,180,10):
        u=np.array([np.cos(np.radians(ang)),np.sin(np.radians(ang))])
        v=np.array([-u[1],u[0]])
        if not any(abs(z[2]@u)>.62 for z in contexts.values()):continue
        def shift(k):
            return cv2.remap(gray,xx+np.float32(k*v[0]),yy+np.float32(k*v[1]),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        contrast=np.minimum(shift(-3),shift(3))-gray
        response=np.zeros_like(gray)
        for k in range(-7,8):
            response+=cv2.remap(np.clip(contrast,-10,40),xx+np.float32(k*u[0]),yy+np.float32(k*u[1]),cv2.INTER_LINEAR)
        response/=15
        y,x=np.where((response>=10)&(response==cv2.dilate(response,np.ones((5,5),np.uint8)))&(mask>0))
        for cy,cx in zip(y,x):
            grid=np.arange(-21,22)[:,None,None]*u+np.arange(-2,3)[None,:,None]*v+[cx,cy]
            z=cv2.remap(contrast,grid.astype('float32'),None,cv2.INTER_LINEAR)
            j=np.argmax(z,axis=1);ok=z[np.arange(len(j)),j]>6
            if not ok[21] or ok[14:29].sum()<12:continue
            start=end=21
            while start>0 and ok[start-1]:start-=1
            while end<42 and ok[end+1]:end+=1
            if end-start<11:continue
            idx=np.arange(start,end+1)
            q=grid[idx,j[idx]]+[x0,y0]
            if np.std(j[idx])>1.15:continue
            lines.append((float(response[cy,cx]),q.astype(np.float32)))
    return [p for _,p in sorted(lines,key=lambda t:-t[0])]

def select_new(ps,weak,lines,context):
    if not context:return []
    orig=cKDTree(np.concatenate(ps))
    extra=[]
    for p in [*weak,*lines]:
        if len(p)<7 or np.linalg.norm(p[-1]-p[0])<8:continue
        if not any(min(np.linalg.norm(end-q) for end in (p[0],p[-1]) for q in z[:2])<65 for z in context.values()):continue
        if np.mean(orig.query(p)[0]<3)>.25:continue
        if any(np.mean(cKDTree(q).query(p)[0]<3)>.4 for q in extra):continue
        extra.append(p)
    return extra

if __name__=='__main__':
    rgb=make_rgb()
    for group in ('L40','L41','L42','C00','C01','C02'):
        bundle,_=load(D/group/'train.pkl')
        index=selected(group)
        for f in sorted((D/group).glob('M4A*_1854*.pkl')):
            doc,cuts,ps,_,cand=load(f)
            key=(f.name.split('_')[0],doc['image_id'])
            info,_=index[key]
            base=rebuild(info,{},bundle,cand)
            ctx=contexts(ps,cand,base,rgb[key])
            _,_,w,_=load(W/group/f.name)
            lines=ridge(rgb[key],ctx)
            nw=select_new(ps,w,lines,ctx)
            slots=assign(cuts,ps+nw,sample_line)
            print(group,key[0][4],len(ctx),len(nw),[int(min(t)>=0) for t in slots],slots[1],[(np.round(nw[z//2-len(ps)][[0,-1]]).astype(int).flatten().tolist()) for z in slots[1] if z//2>=len(ps)])

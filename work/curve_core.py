import numpy as np

def fit_bezier(points,tol=2.0):
    p=np.asarray(points,dtype=float)
    if len(p)<2:return []
    p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-8]]
    if len(p)<2:return []
    # Fit densely sampled polylines, not only sparse vertices: otherwise a cubic
    # can interpolate three vertices while making a large excursion between them.
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    samples=np.unique(np.r_[arc,np.linspace(0,arc[-1],max(2,int(np.ceil(arc[-1]/1.5))+1))])
    p=np.column_stack([np.interp(samples,arc,p[:,k]) for k in range(2)])
    return _fit_dense(p,tol)

def _fit_dense(p,tol):
    if len(p)==3:return _fit_dense(p[:2],tol)+_fit_dense(p[1:],tol)
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t/=t[-1]
    A=np.array([(1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3]).T
    if len(p)==2:ctrl=np.array([p[0],p[0]+(p[1]-p[0])/3,p[0]+(p[1]-p[0])*2/3,p[1]])
    else:
        inner=np.linalg.lstsq(A[:,1:3],p-A[:,0,None]*p[0]-A[:,3,None]*p[-1],rcond=None)[0];ctrl=np.vstack([p[0],inner,p[-1]])
    err=np.linalg.norm(A@ctrl-p,axis=1)
    if err.max()>tol and len(p)>3:
        idx=max(1,min(len(p)-2,int(err.argmax())));return _fit_dense(p[:idx+1],tol)+_fit_dense(p[idx:],tol)
    return [{'control_points':np.round(ctrl,4).tolist(),'max_fit_error_px':round(float(err.max()),4),'rms_fit_error_px':round(float(np.sqrt(np.mean(err**2))),4)}]

def simplify(points,epsilon=.5):
    p=np.asarray(points,dtype=float)
    if len(p)<=2:return p
    v=p[-1]-p[0];l2=v@v
    if l2<1e-12:dist=np.linalg.norm(p-p[0],axis=1)
    else:
        t=np.clip((p-p[0])@v/l2,0,1);dist=np.linalg.norm(p-(p[0]+t[:,None]*v),axis=1)
    idx=int(dist.argmax())
    if dist[idx]>epsilon:return np.vstack([simplify(p[:idx+1],epsilon)[:-1],simplify(p[idx:],epsilon)])
    return p[[0,-1]]

def curve_samples(seg,n=60):
    t=np.linspace(0,1,n);A=np.array([(1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3]).T
    return A@np.asarray(seg['control_points'])

def refit_document(doc):
    for c in doc['curves']:
        c['bezier_segments']=fit_bezier(c['centerline'],doc.get('fit_tolerance_px',2.0))
        c['length_px']=round(float(np.linalg.norm(np.diff(c['centerline'],axis=0),axis=1).sum()),2)
    return doc

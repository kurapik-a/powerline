from links import *
from detection_metrics import score_image
from eval_ext_val15 import _match_instances_at_tol,point_f1
import metrics as fm
from collections import Counter
def official(m,rgb,b):
    # Restore default gap for all non-guided cases. The scaled variant uses 120*s.
    return build(m,1,rgb,b,max_gap=g.MAX_GAP_DEFAULT)
def features_at(ps,e):
    a,b=e
    ends=[ps[k//2][-(k%2)] for k in e]
    other=[p for j,p in enumerate(ps) if j not in (a//2,b//2)]
    if not other:return 100.,100.
    near=cKDTree(np.concatenate(other)).query(ends)[0]
    return min(near),max(near)
def accept(z,mode):
    d=z['gap']; short=d<10
    crowded=z['near']<=5
    bend=z['par']<.97 or z['lat']>3
    joint=d<.5 and (crowded or z['lo']<32)
    if joint or (d>=3 and bend and (crowded or z['heat']>.5)):return False
    if mode=='light':return True
    if short and crowded and (z['lo']<24 or z['par']<.99 or z['cos']<.95):return False
    if d>=10 and z['lat']>2 and z['par']<.985:return False
    if mode=='guard':return True
    return not (short and (crowded or z['lo']<20)) and not (z['par']<.98 and d>3)
def variants(rec):
    ps,n,base,sel,z,cache=rec
    for e,x in z.items():
        x['near'],x['far']=features_at(ps,e)
    yield 'A4',ps[:n],base
    yield 'anchored',ps,sel
    yield 'local',ps,{e:v for e,v in sel.items() if e not in z or safe_local(z[e])}
    for mode in ['light','guard','strict']:
        yield mode,ps,{e:v for e,v in sel.items() if e not in z or accept(z[e],mode)}
def safe_local(x):
    if x['gap']<.5 and x['near']<3:return False
    if x['gap']>=3 and x['par']<.985 and x['lat']>1.5 and x['heat']>.4:return False
    if x['gap']<10 and x['near']<4 and (x['lo']<20 or x['cos']<.95):return False
    return True
def test():
    d={'instances':[{'fragments':[{'polyline_xy':[[0,y],[100,y]]}]} for y in (0,20)]}
    ps=[np.array([[0,0],[35,0]]),np.array([[55,0],[100,0]]),np.array([[55,20],[100,20]]),np.array([[0,90],[20,90]])]
    ids=ext_owners(ps,d,4)
    assert [category(ids,(1,b)) for b in (2,4,6)]==['same','cross','unknown']
    for b in (2,4):
        e=(1,b)
        for vis in (False,True):
            pi=assemble(ps,{e:vis},{e:dict(dist=20,cat_pts=np.linspace(ps[0][-1],ps[b//2][0],10))})
            assert len(pi)==3 and category(ids,e)==('same' if b==2 else 'cross')
def score(tag,variants=variants,prefix=''):
    src=O/'cache'/tag
    out=O/'cache'/('final_'+tag)
    out.mkdir(parents=True,exist_ok=True)
    _,va=old.load_confirmed_docs()
    rows=[];edges=[]
    for reg,i,rgb,d,cuts in cases(va):
        name=f'{reg}_{i}.pkl'
        f=out/name
        if not f.exists():
            for j in range(1800):
                if (src/name).exists():break
                time.sleep(1)
            if reg=='ext' and rgb.shape[1]>1000:
                pre=O/'cache'/('edges_'+tag)/name
                if pre.exists():rec=load(pre)
                else:
                    m,s=load(src/name);rec=build(m,s,rgb,load(src/'fit.pkl'));del m
            else:
                m,_=load(src/name);rec=official(m,rgb,load(src/'fit.pkl'));del m
            save(f,rec)
        rec=load(f)
        for x in rec[4].values():x['guided']=reg=='ext' and max(rgb.shape[:2])>1000
        if reg=='ext':
            st=next(r['scale_vs_864'] for r in items if r['id']==i)
            gt=[[np.array(q['polyline_xy'],float) for q in ins['fragments']] for ins in d['instances']]
            write(O/f'{prefix}{tag}_{i}_pre.json',dict(paths=[p.tolist() for p in rec[0]],links={mode:[[int(u),int(v),bool(vis)] for (u,v),vis in sel.items()] for mode,ps,sel in variants(rec)}))
        for mode,ps,sel in variants(rec):
            pi=assemble(ps,sel,rec[-1])
            for unit,tol in ([('nat',4.),('eq',4.*st)] if reg=='ext' else [('nat',4.)]):
                if reg=='ext':
                    own=ext_owners(ps,d,tol)
                    tp,fp,fn=_match_instances_at_tol(pi,gt,tol)
                    p,npred,r,ngt=point_f1(pi,d,tol)
                else:
                    own=[z[0] for z in g._assign_paths_to_gt(ps,d)]
                    ins=score_image(pi,old.docs_to_truth(d),thresholds=(4,),width=d['width'],height=d['height'])['detection']['4']['instance']
                    tp=ins['tp'];fp=ins['pred']-tp;fn=ins['gt']-tp
                    p=npred=r=ngt=0
                counts=Counter(category(own,e) for e in sel)
                if mode=='anchored':
                    for e,vis in sel.items():
                        if e in rec[4]:edges.append(dict(reg=reg,i=i,unit=unit,u=e[0],v=e[1],label=category(own,e),visible=int(vis),**rec[4][e]))
                c,_,_=measure(assign(cuts,ps,sample_line) if cuts else [],[dict(a=a,b=b) for a,b in sel],own)
                assert (counts['cross'],counts['unknown'])==(c['cross'],c['unknown'])
                rows.append(dict(tag=tag,reg=reg,i=i,mode=mode,unit=unit,itp=tp,ifp=fp,ifn=fn,p=p,npred=npred,r=r,ngt=ngt,same=counts['same'],**c))
        if reg=='val':csvout(O/f'{prefix}{tag}_val.csv',rows)
    csvout(O/f'{prefix}{tag}_result.csv',rows)
    if edges:csvout(O/f'{prefix}{tag}_audit.csv',edges)
    print(tag,len(rows),flush=True)
if __name__=='__main__':
    test()
    for tag in sys.argv[1:]:score(tag)

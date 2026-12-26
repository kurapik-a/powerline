from refine import *
def profile(rgb,z):
    p,q,u,d,_,_=z
    n=np.array([-u[1],u[0]])
    t=np.linspace(-8,d+8,round(d+17))
    xy=p+t[:,None,None]*u+np.arange(-3,4)[None,:,None]*n
    val=cv2.remap(rgb,xy.astype(np.float32),None,cv2.INTER_LINEAR).mean(2)
    mid=np.median(val[(t>.35*d)&(t<.65*d)])
    diff=abs(val-mid)
    left=np.median(diff[t<-1])
    right=np.median(diff[t>d+1])
    inner=diff[(t>=5)&(t<=d-5)]
    return np.round([left,right,np.mean(inner),np.percentile(inner,90),mid],2)
def anchors(ps,cand,base,rgb):
    curves=proposals(cand[-1]);used={j for e in base for j in e}
    return {e:z for e,z in curves.items() if not set(e)&used and z[-1]<.6 and texture(rgb,*e,cand[-1])[2]<5}
if __name__=='__main__':
    rgb=make_rgb()
    group='L40';bundle,_=load(D/group/'train.pkl')
    for (reg,iid),(info,extra) in selected(group).items():
        if not iid.startswith('1854') or reg=='val':continue
        file=reg+'_'+iid+'.pkl'
        doc,cuts,ps,_,cand=load(D/group/file)
        base=rebuild(info,{},bundle,cand);cap={**base,**extra}
        _,_,weak,_=load(W/group/file)
        x=rgb[reg,iid];ctx=anchors(ps,cand,base,x)
        rows,q=candidates(ps,cand,base,cap,x,weak,ridge(x,ctx),ctx)
        for cost,a,b,z in rows[:12]:
            print(reg[4],round(float(cost),2),a,b,z[0].round().astype(int),z[1].round().astype(int),profile(x,z))

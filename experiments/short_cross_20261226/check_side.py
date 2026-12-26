from refine import *
from metrics import distances
rgb=make_rgb()
for group in ('L40','L41','L42','C00','C01','C02'):
    b,_=load(D/group/'train.pkl')
    for (reg,iid),(info,extra) in selected(group).items():
        if not iid.startswith('1854') or reg=='val':continue
        file=reg+'_'+iid+'.pkl'
        doc,cuts,ps,_,cand=load(D/group/file)
        base=rebuild(info,{},b,cand);cap={**base,**extra}
        _,_,weak,_=load(W/group/file)
        low,ac=recovery(ps,cand,base,cap,rgb[reg,iid],weak)
        p,s=attach(ps,cap,ac)
        slot=assign(cuts,p,sample_line)
        u=info['slots']
        print(group,reg[4],len(ps),[(j,int(min(u[j])>=0),int(min(t)>=0),int(tuple(sorted(t)) in s)) for j,t in enumerate(slot) if j!=2],
              'new',[(a,b) for a,b in s if b//2>=len(ps)])
        if ac and group=='L40':
            rr,w=ac
            print([(round(c,2),a,b,tuple(map(int,z[0])),tuple(map(int,z[1]))) for c,a,b,z in rr[:6]])

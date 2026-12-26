from scoring import *
from refine import *
import pandas as pd
def main():
    torch.set_num_threads(1)
    rgb=make_rgb()
    for group in ('L40','L41','L42','C00','C01','C02'):
        b,_=load(D/group/'train.pkl')
        ref=pd.read_csv(W/(group+'_cases.csv'))
        ref=ref[ref.arm=='cap72'].set_index(['reg','image'])
        rows=[];events=[];new=[]
        for (reg,iid),(info,extra) in selected(group).items():
            file=reg+'_'+iid+'.pkl'
            doc,cuts,ps,_,cand=load(D/group/file)
            meta=dict(front=group[:2],seed=int(group[-1]),reg=reg,image=iid)
            base=rebuild(info,{},b,cand);cap={**base,**extra}
            stats=edge_data(ps,cand,cap,extra)
            owners=info['owners'];slots=np.asarray(info['slots'],int).reshape(-1,2)
            zone=zones(ps,cand[-1],stats,owners,crossings(doc))
            cache=dict(zip(cand[0],cand[4]));memo={}
            _,_,weak,_=load(W/group/file)
            low,allc=recovery(ps,cand,base,cap,rgb[reg,iid],weak)
            local=protect(cap,stats)
            options={k:(ps,protect(cap,stats,k)) for k in ['tangent','moderate','selective']}
            options.update(weakSide=attach(ps,cap,low),imageSide=attach(ps,cap,allc),
                           joint=attach(ps,local,allc),one=attach(ps,local,allc,1),
                           midJoint=attach(ps,options['moderate'][1],allc))
            for arm,(paths,sel) in options.items():
                assert len(set(j for e in sel for j in e))==2*len(sel)
                key=(tuple(sel),tuple(id(p) for p in paths[len(ps):]))
                if key not in memo:
                    if len(paths)>len(ps):
                        o=[v[0] for v in g._assign_paths_to_gt(paths,doc)]
                        s=assign(cuts,paths,sample_line)
                    else:o,s=owners,slots
                    pi=assemble(paths,sel,cache)
                    memo[key]=score(doc,cuts,paths,pi,sel,s,o,reg,meta['seed']),o,s
                sc,o,s=memo[key]
                rows.append({**meta,'arm':arm,**sc})
                for e,z in zone.items():
                    if e in sel:events.append({**meta,'arm':arm,'a':e[0],'b':e[1],**z})
                for a,k in sel:
                    if k//2<len(ps):continue
                    i,j=o[a//2],o[k//2]
                    label='unknown' if min(i,j)<0 else 'same' if i==j else 'cross'
                    new.append({**meta,'arm':arm,'a':a,'b':k,'paths_added':1+int(a//2>=len(ps)),
                        'label':label,'hit':any(sorted(pair)==[a,k] for pair in s)})
        old.write_csv(W/(group+'_refined.csv'),rows)
        old.write_csv(W/(group+'_restricted.csv'),events)
        if new:old.write_csv(W/(group+'_added.csv'),new)
        print(group,len(rows),len(new),flush=True)
if __name__=='__main__':main()

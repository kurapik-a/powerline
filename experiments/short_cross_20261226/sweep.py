from scoring import *
from strategy import filter_edges
import pandas as pd
from functools import lru_cache
def main():
    torch.set_num_threads(1)
    ref=pd.read_csv(N/'limit_cases.csv')
    ref=ref[ref.arm=='cap72'].set_index(['front','seed','reg','image'])
    trees={}
    for group in ('L40','C00','L41','C01','L42','C02'):
        b,_=load(D/group/'train.pkl')
        rows=[];events=[]
        for (reg,iid),(info,extra) in selected(group).items():
            doc,cuts,ps,_,cand=load(D/group/(reg+'_'+iid+'.pkl'))
            meta=dict(front=group[:2],seed=int(group[-1]),reg=reg,image=iid)
            if (reg,iid) not in trees:trees[reg,iid]=crossings(doc)
            base=rebuild(info,extra,b,cand)
            stats=edge_data(ps,cand,base,extra)
            owners=info['owners'];slots=np.asarray(info['slots'],int).reshape(-1,2)
            zone=zones(ps,cand[-1],stats,owners,trees[reg,iid])
            cache=dict(zip(cand[0],cand[4]));memo={}
            for arm in ('cap72','weak','crowd','guard','strict','blanket'):
                sel=filter_edges(base,stats,arm)
                key=tuple(sel)
                if key not in memo:
                    pi=assemble(ps,sel,cache)
                    memo[key]=score(doc,cuts,ps,pi,sel,slots,owners,reg,meta['seed'])
                if arm=='cap72':
                    expected=ref.loc[tuple(meta.values())]
                    for k,v in memo[key].items():
                        if k in expected:assert v==expected[k],(iid,k,v,expected[k])
                rows.append({**meta,'arm':arm,**memo[key]})
                for e,z in zone.items():
                    if e in sel:events.append({**meta,'arm':arm,'a':e[0],'b':e[1],**z})
        old.write_csv(W/(group+'_cases.csv'),rows)
        old.write_csv(W/(group+'_zones.csv'),events)
        print(group,len(rows),flush=True)
if __name__=='__main__':main()

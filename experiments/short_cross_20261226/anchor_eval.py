from paired import *
from scoring import score,crossings,zones
import pandas as pd
def main():
    torch.set_num_threads(1)
    rgb=make_rgb()
    for group in ('L40','L41','L42','C00','C01','C02'):
        b,_=load(D/group/'train.pkl')
        prev=pd.read_csv(W/(group+'_paired.csv'))
        ref=prev[prev.arm=='pair'].set_index(['reg','image'])
        rows=[];events=[]
        for (reg,iid),(info,extra) in selected(group).items():
            file=reg+'_'+iid+'.pkl'
            doc,cuts,ps,_,cand=load(D/group/file)
            meta=dict(front=group[:2],seed=int(group[-1]),reg=reg,image=iid)
            base=rebuild(info,{},b,cand);cap={**base,**extra}
            stats=edge_data(ps,cand,cap,extra)
            owners=info['owners']
            zone=zones(ps,cand[-1],stats,owners,crossings(doc))
            oldsel=compact(cap,stats)
            sel=compact(cap,stats,'anchored')
            if sel==oldsel:
                sc=ref.loc[reg,iid].drop(['front','seed','arm']).to_dict()
            else:
                _,_,weak,_=load(W/group/file)
                paths,sel,pi=associate_paired(ps,cand,base,cap,rgb[reg,iid],weak,'anchored')
                sc=score(doc,cuts,paths,pi,sel,assign(cuts,paths,sample_line),[v[0] for v in g._assign_paths_to_gt(paths,doc)],reg,meta['seed'])
            rows.append({**meta,'arm':'anchored',**sc})
            for e,z in zone.items():
                if e in sel:events.append({**meta,'arm':'anchored','a':e[0],'b':e[1],**z})
        old.write_csv(W/(group+'_anchor.csv'),rows)
        old.write_csv(W/(group+'_anchorzones.csv'),events)
        print(group,flush=True)
if __name__=='__main__':main()

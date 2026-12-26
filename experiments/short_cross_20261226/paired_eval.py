from paired import *
from scoring import score,crossings,zones,distances
import pandas as pd
def main():
    torch.set_num_threads(1)
    rgb=make_rgb()
    trees={}
    for group in ('L40','L41','L42','C00','C01','C02'):
        b,_=load(D/group/'train.pkl')
        table=pd.read_csv(W/(group+'_cases.csv'))
        ref=table[table.arm=='cap72'].set_index(['reg','image'])
        rows=[];detail=[];events=[];new=[]
        for (reg,iid),(info,extra) in selected(group).items():
            file=reg+'_'+iid+'.pkl'
            doc,cuts,ps,_,cand=load(D/group/file)
            meta=dict(front=group[:2],seed=int(group[-1]),reg=reg,image=iid)
            base=rebuild(info,{},b,cand);cap={**base,**extra}
            stats=edge_data(ps,cand,cap,extra)
            if (reg,iid) not in trees:trees[reg,iid]=crossings(doc)
            zone=zones(ps,cand[-1],stats,info['owners'],trees[reg,iid])
            _,_,weak,_=load(W/group/file)
            opts=paired_only(ps,rescue(ps,cand,base,cap,rgb[reg,iid],weak))
            memo={}
            for arm in ['compact','pairOnly','pair','pairPlus']:
                short=cap if arm=='pairOnly' else compact(cap,stats,arm=='pairPlus')
                paths,sel=attach(ps,short,opts if arm!='compact' else [],1)
                assert len(sel)*2==len(set(t for e in sel for t in e))
                key=tuple(sel)
                if key not in memo:
                    if len(paths)>len(ps):
                        o=[v[0] for v in g._assign_paths_to_gt(paths,doc)]
                        s=assign(cuts,paths,sample_line)
                    else:o,s=info['owners'],np.array(info['slots'],int).reshape(-1,2)
                    if sel==cap:
                        sc=ref.loc[reg,iid].drop(['front','seed','arm']).to_dict()
                    else:
                        pi=assemble(paths,sel,dict(zip(cand[0],cand[4])))
                        sc=score(doc,cuts,paths,pi,sel,s,o,reg,meta['seed'])
                    memo[key]=sc,o,s
                sc,o,s=memo[key]
                rows.append({**meta,'arm':arm,**sc})
                for e,z in zone.items():
                    if e in sel:events.append({**meta,'arm':arm,'a':e[0],'b':e[1],**z})
                for i,(c,pair) in enumerate(zip(cuts,s)):
                    gt=np.array(c['hidden_gt'])
                    if distances(gt[[len(gt)//2]],gt[[0,-1]])[0]<.8:continue
                    before=info['slots'][i]
                    detail.append({**meta,'arm':arm,'cut':i,'old_both':min(before)>=0,'old_direct':tuple(sorted(before)) in cap,'left':pair[0]>=0,'right':pair[1]>=0,'both':min(pair)>=0,'direct':tuple(sorted(pair)) in sel})
                for a,k in sel:
                    if k//2<len(ps):continue
                    i,j=o[a//2],o[k//2]
                    new.append({**meta,'arm':arm,'a':a,'b':k,'label':'unknown' if min(i,j)<0 else 'same' if i==j else 'cross','hit':any(sorted(pair)==[a,k] for pair in s)})
        old.write_csv(W/(group+'_paired.csv'),rows)
        old.write_csv(W/(group+'_partial.csv'),detail)
        old.write_csv(W/(group+'_regions.csv'),events)
        if new:old.write_csv(W/(group+'_inserted.csv'),new)
        print(group,len(new),flush=True)
if __name__=='__main__':main()

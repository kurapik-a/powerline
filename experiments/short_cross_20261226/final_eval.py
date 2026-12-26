from final_policy import *
from scoring import score
from metrics import distances
import pandas as pd
def main():
    torch.set_num_threads(1)
    rgb=make_rgb()
    for group in ('L40','L41','L42','C00','C01','C02'):
        b,_=load(D/group/'train.pkl')
        rows=[];detail=[];new=[]
        for (reg,iid),(info,extra) in selected(group).items():
            file=reg+'_'+iid+'.pkl'
            doc,cuts,ps,_,cand=load(D/group/file)
            meta=dict(front=group[:2],seed=int(group[-1]),reg=reg,image=iid)
            base=rebuild(info,{},b,cand);cap={**base,**extra}
            _,_,weak,_=load(W/group/file)
            paths,sel,pi=decode(ps,cand,base,cap,rgb[reg,iid],weak)
            assert 2*len(sel)==len({t for e in sel for t in e})
            assert all(not v for e,v in sel.items() if e not in cap)
            o=[v[0] for v in g._assign_paths_to_gt(paths,doc)]
            s=assign(cuts,paths,sample_line)
            sc=score(doc,cuts,paths,pi,sel,s,o,reg,meta['seed'])
            rows.append({**meta,'arm':'boundary',**sc})
            for i,(c,pair) in enumerate(zip(cuts,s)):
                gt=np.array(c['hidden_gt'])
                if distances(gt[[len(gt)//2]],gt[[0,-1]])[0]<.8:continue
                before=info['slots'][i]
                detail.append({**meta,'cut':i,'old_both':min(before)>=0,'old_direct':tuple(sorted(before)) in cap,'left':pair[0]>=0,'right':pair[1]>=0,'both':min(pair)>=0,'direct':tuple(sorted(pair)) in sel})
            for a,k in sel:
                if k//2<len(ps):continue
                i,j=o[a//2],o[k//2]
                label='unknown' if min(i,j)<0 else 'same' if i==j else 'cross'
                new.append({**meta,'arm':'boundary','a':a,'b':k,'paths_added':1+int(a//2>=len(ps)),'label':label,'hit':any(sorted(pair)==[a,k] for pair in s)})
        old.write_csv(W/(group+'_last.csv'),rows)
        old.write_csv(W/(group+'_cuts.csv'),detail)
        if new:old.write_csv(W/(group+'_rescued.csv'),new)
        print(group,len(new),sum(r['both'] for r in detail),sum(r['direct'] for r in detail),flush=True)
if __name__=='__main__':main()

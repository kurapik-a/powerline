from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
N=Path(__file__).resolve().parent
D=N.parent/'fair_assoc_20261226'
def put(x,n):x.to_csv(N/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8g')
def stack(n):return pd.concat([pd.read_csv(f) for f in sorted(N.glob('???_'+n+'.csv'))],ignore_index=True)
def stats(x,keys):
    s=x.drop(columns='seed').groupby(keys).agg(['mean','std'])
    s.columns=['_'.join(c) for c in s.columns]
    return s.reset_index()
def rate(x,y):return 100*x/y if y else np.nan
def report(x):
    r=x.sum(numeric_only=True)
    out={k:r[k] for k in 'cross links unknown complete ep_hit gap abs_count cuts both continuous recovered tp fp fn instance4_tp instance4_pred instance4_gt'.split()}
    for lev in ('instance','fragment'):
        for t in '248':
            k=lev+t
            out[k]=rate(2*r[k+'_tp'],r[k+'_gt']+r[k+'_pred'])
    return dict(**out,cwsr=rate(r.cross,r.links-r.unknown),unknown_pct=rate(r.unknown,r.links),
                mae=r.abs_count/len(x),recovery=rate(r.recovered,r.cuts),edge_f1=rate(2*r.tp,2*r.tp+r.fp+r.fn))
def intervals(x,name='bootstrap'):
    rng=np.random.default_rng(20261226)
    res=[]
    for (front,reg),u in x.groupby(['front','reg']):
        ids=sorted(u.image.unique())
        n=len(ids)
        h=rng.multinomial(n,np.full(n,1/n),size=4000)
        tab={}
        for arm,z in u.groupby('arm'):
            def count(k):return h@z.pivot(index='image',columns='seed',values=k).loc[ids].values
            def avg(a,b):return np.nanmean(100*a/np.where(b,b,np.nan),axis=1)
            tab[arm]={'instance4':avg(2*count('instance4_tp'),count('instance4_pred')+count('instance4_gt')),
                      'cwsr':avg(count('cross'),count('links')-count('unknown'))}
            if reg.startswith('M4A'):
                tab[arm]['edge_f1']=avg(2*count('tp'),2*count('tp')+count('fp')+count('fn'))
        for arm in tab:
            for field in tab[arm]:
                lo,hi=np.nanpercentile(tab[arm][field]-tab['A4'][field],[2.5,97.5])
                res.append(dict(front=front,reg=reg,arm=arm,metric=field,lo=lo,hi=hi))
    put(pd.DataFrame(res),name)
def main():
    x=stack('images')
    assert len(x)==6*79*11
    baseline=pd.concat([pd.read_csv(f) for f in D.glob('???/images.csv')])
    x=pd.concat([x,baseline[baseline.arm=='A1'][x.columns]],ignore_index=True)
    assert not x.duplicated(['front','seed','arm','reg','image']).any()
    sub=x[(x.reg=='val')&~x.image.str.startswith('1854')].copy()
    sub['reg']='without1854'
    x=pd.concat([x,sub],ignore_index=True)
    res=[]
    for (front,seed,reg,arm),u in x.groupby(['front','seed','reg','arm']):
        res.append(dict(front=front,seed=seed,reg=reg,arm=arm,**report(u)))
    w=pd.DataFrame(res)
    keys=['front','reg','arm']
    put(w,'per_seed')
    put(stats(w,keys),'summary')
    a=w.set_index(['front','reg','seed','arm'])
    ref=a.xs('A4',level='arm')
    deltas=pd.concat([(a.xs(k,level='arm')-ref).reset_index().assign(arm=k) for k in w.arm.unique()])
    put(deltas,'paired')
    put(stats(deltas,keys),'paired_summary')
    intervals(x)
    if (N/'limits_verified.json').exists():
        limits=pd.read_csv(N/'limit_cases.csv')
        controls=x[(x.arm=='A4')&(x.reg!='without1854')]
        merged=pd.concat([limits,controls],ignore_index=True)
        assert len(merged)==474*5
        ref=x[x.arm=='combined'].query("reg=='val'").set_index(['front','seed','image']).sort_index()
        for arm in limits.arm.unique():
            y=limits[(limits.arm==arm)&(limits.reg=='val')].set_index(['front','seed','image']).sort_index()
            pd.testing.assert_frame_equal(y.drop(columns='arm'),ref.drop(columns='arm'),check_dtype=False)
        intervals(merged,'limit_bootstrap')
    curves=stack('curves')
    assert len(curves)==11*6*11
    put(curves.groupby(['front','arm','reg'])[['matched','original','expanded','hit','busy']].sum().reset_index(),'curvature')
    put(stack('changes').groupby(['front','arm','reg','render','flag']).size().rename('n').reset_index(),'added_edges')
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    inputs=json.loads((D/'inputs.json').read_text(encoding='utf8'))
    for k,v in inputs.items():assert sha(N.parents[1]/k)==v,k
    cache=json.loads((N/'cache_sha.json').read_text())
    for k,v in cache.items():assert sha(D/k)==v,k
    outputs={p.name:sha(p) for p in N.iterdir() if p.suffix in ('.py','.csv')}
    (N/'complete.json').write_text(json.dumps(dict(main='082e4ad',seeds=[0,1,2],fronts=['L4','C0'],inputs=len(inputs),cache=len(cache),A4_images=474,new_and_replayed=6*79*11,test_sealed=True,limits=(N/'limits_verified.json').exists(),outputs=outputs),indent=2))
if __name__=='__main__':main()

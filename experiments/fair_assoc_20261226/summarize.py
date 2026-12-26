from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
D=Path(__file__).resolve().parent
def put(x,name):x.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8g')
def stack(name):
    files=sorted(D.glob('???/'+name+'.csv'))
    assert len(files)==6,files
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
def paired(df,idx,ref):
    w=df.set_index(idx+['arm','seed']).sort_index()
    assert not w.index.duplicated().any()
    up=w.xs(ref,level='arm')
    ds=[]
    for arm in df.arm.unique():
        if arm==ref:continue
        delta=(up-w.xs(arm,level='arm')).reset_index()
        delta['delta']=ref+' - '+arm
        ds.append(delta)
    return pd.concat(ds,ignore_index=True)
def summary(x,idx):
    t=x.drop(columns='seed').groupby(idx).agg(['mean','std','count'])
    t.columns=['_'.join(k) for k in t.columns]
    return t.reset_index()
def bootstrap(images):
    out=[]
    rng=np.random.default_rng(20261226)
    for (front,reg),sub in images.groupby(['front','reg']):
        ids=sorted(sub.image.unique())
        n=len(ids)
        counts=rng.multinomial(n,np.full(n,1/n),size=4000)
        weights=np.vstack([np.ones(n),counts])
        tab={}
        for arm,x in sub.groupby('arm'):
            def rate(num,den):
                def sums(key):
                    a=x.pivot(index='image',columns='seed',values=key).loc[ids].to_numpy()
                    return weights@a
                b=sum(sums(k) for k in den)
                return np.nanmean(100*len(num)*sums(num[0])/np.where(b,b,np.nan),axis=1)
            v={'instance4':rate(['instance4_tp']*2,['instance4_gt','instance4_pred'])}
            if reg!='val':
                v.update(edge_f1=rate(['tp']*2,['tp','tp','fp','fn']),recovery=rate(['recovered'],['cuts']))
                if arm!='A0':
                    x=x.copy()
                    x['attributed']=x.links-x.unknown
                    v.update(cwsr=rate(['cross'],['attributed']))
            tab[arm]=v
        for arm,v in tab.items():
            if arm=='A4':continue
            for metric,a in v.items():
                diff=tab['A4'][metric]-a
                left,right=np.nanpercentile(diff[1:],[2.5,97.5])
                out.append(dict(front=front,reg=reg,delta='A4 - '+arm,metric=metric,n=n,value=diff[0],lo=left,hi=right))
    put(pd.DataFrame(out),'image_bootstrap')
def main():
    base=D.parent/'light_hr_3seeds_v1_20261225/comparison'
    v3=D.parent/'bv_physcat_assoc_v3_20261225/comparison'
    scores=stack('scores')
    images=stack('images')
    assert len(scores)==6*4*17 and len(images)==6*79*17
    for _,r in images.groupby(['front','seed','reg','image']):
        assert r.arm.nunique()==17
        for y in (r.cuts,r.both,r.continuous,r.tp+r.fn):assert y.nunique()==1
        assert ((r.tp<=r.recovered)&(r.recovered<=r.both)&(r.cross+r.unknown<=r.links)).all()
    for reg in ['val','M4A-Spacer','M4A-Glare','M4A-LowContrast']:
        if reg=='val':
            prev=[base/'bv_physcat_v3_val22_per_seed.csv',v3/'per_seed_val22_metrics.csv']
        else:prev=[base/'bv_physcat_v3_m4a_per_seed.csv',v3/'m4a_per_seed_metrics.csv']
        for fe,f in zip(['L4','C0'],prev):
            ref=pd.read_csv(f)
            ref=ref[ref.frontend.str.startswith(fe)]
            if reg!='val':ref=ref[ref.regime==reg]
            for arm in ['A0','A1','A3','A4']:
                r=ref[ref.arm.str.startswith(arm)].sort_values('seed')
                t=scores.query('front==@fe and reg==@reg and arm==@arm').sort_values('seed')
                assert len(r)==len(t)==3
                assert np.allclose(r.inst_f1_4,t.instance4,atol=.0001),(fe,reg,arm,r.inst_f1_4,t.instance4)
                if reg=='val':
                    for a,b in [('complete_218','complete'),('gap_223','gap'),('ep_hit_446','ep_hit'),('count_mae','mae')]:
                        assert np.allclose(r[a],t[b]),(a,b)
                else:assert np.allclose(r.link_cross_fp,t.cross)
    for k in ['all','curved','flat']:
        for m in ['line','bezier','raw']:scores[k+'_quad_minus_'+m]=scores[k+'_quad']-scores[k+'_'+m]
    put(scores,'per_seed')
    idx=['front','reg']
    put(summary(scores,idx+['arm']),'summary')
    delta=paired(scores,idx,'A4')
    put(delta,'paired_seeds')
    put(summary(delta,idx+['delta']),'paired_summary')
    bootstrap(images)
    f=pd.read_csv(D/'front.csv')
    assert len(f)==24
    ref=pd.read_csv(base/'per_seed_local_metrics.csv')
    ref=ref[ref.arm.str.startswith('L4')].sort_values(['decoder','seed'])
    current=f[f.arm=='full'].sort_values(['decoder','seed'])
    for k in set(current)&set(ref)-{'decoder','arm'}:
        assert np.allclose(current[k],ref[k],atol=.0051),(k,current[k],ref[k])
    put(summary(f,['decoder','arm']),'front_summary')
    put(summary(paired(f,['decoder'],'full'),['decoder','delta']),'front_paired')
    inputs=json.loads((D/'inputs.json').read_text(encoding='utf8'))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    for p,h in inputs.items():assert sha(D.parents[1]/p)==h,p
    (D/'complete.json').write_text(json.dumps(dict(front_states=3,backend_states=6,arms=17,images=len(images),
        baseline_checks=96,inputs_verified=len(inputs),test_sealed=True,
        outputs={p.name:sha(p) for p in D.iterdir() if p.suffix in ['.py','.csv']}),indent=2))
if __name__=='__main__':main()

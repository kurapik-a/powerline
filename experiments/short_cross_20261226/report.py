from features import *
from summary import report,stats
import pandas as pd
def stack(s):
    return pd.concat([pd.read_csv(f) for f in sorted(W.glob('???_'+s+'.csv'))],ignore_index=True)
def put(x,n):x.to_csv(W/(n+'.csv'),index=False,float_format='%.8g',encoding='utf-8-sig')
def boot(y):
    rng=np.random.default_rng(20261226)
    rows=[]
    for (f,r),u in y.groupby(['front','reg']):
        ids=sorted(u.image.unique())
        n=len(ids)
        h=rng.multinomial(n,np.full(n,1/n),size=4000)
        tab={}
        for arm,z in u.groupby('arm'):
            def total(k):return h@z.pivot(index='image',columns='seed',values=k).loc[ids].values
            def avg(a,b):return np.nanmean(100*a/np.where(b,b,np.nan),axis=1)
            tab[arm]={'instance4':avg(2*total('instance4_tp'),total('instance4_pred')+total('instance4_gt')),
                'cwsr':avg(total('cross'),total('links')-total('unknown'))}
            if r!='val':tab[arm]['edge_f1']=avg(2*total('tp'),2*total('tp')+total('fp')+total('fn'))
        for a,v in tab.items():
            for k,x in v.items():
                lo,hi=np.nanpercentile(x-tab['cap72'][k],[2.5,97.5])
                rows.append(dict(front=f,reg=r,arm=a,metric=k,lo=lo,hi=hi))
    put(pd.DataFrame(rows),'bootstrap')
def main():
    x=pd.concat([stack(k) for k in ('cases','refined','last','paired','anchor')],ignore_index=True)
    assert not x.isna().any().any()
    assert len(x)==474*20 and not x.duplicated(['front','seed','reg','arm','image']).any()
    assert (x.groupby(['front','seed','reg','image']).arm.nunique()==20).all()
    assert (x.direct<=x.dual).all() and (x.cross+x.unknown<=x.links).all()
    zones=pd.concat([stack(k) for k in ('zones','restricted','regions','anchorzones')],ignore_index=True)
    zz=zones[zones.intersection].copy()
    zz.zone='GT12'
    zones=pd.concat([zones,zz],ignore_index=True)
    t=zones.groupby(['front','arm','zone','reg','label']).size().unstack(fill_value=0).reset_index()
    put(t,'regions_total')
    put(zz,'intersection_edges')
    out=[]
    for (f,s,r,a),u in x.groupby(['front','seed','reg','arm']):
        out.append(dict(front=f,seed=s,reg=r,arm=a,**report(u),**{k:u[k].sum() for k in ['curved','dual','direct','empty_fp']}))
    y=pd.DataFrame(out)
    put(y,'per_seed')
    put(stats(y,['front','reg','arm']),'summary')
    v=y.set_index(['front','reg','seed','arm'])
    ref=v.xs('cap72',level='arm')
    pairs=pd.concat([(v.xs(a,level='arm')-ref).reset_index().assign(arm=a) for a in x.arm.unique()])
    put(pairs,'paired_delta')
    put(stats(pairs,['front','reg','arm']),'paired_summary')
    boot(x[x.arm.isin(['cap72','compact','pair','pairPlus','moderate','selective','anchored'])])
    curve=stack('partial')
    put(curve,'curved_records')
    ins=stack('inserted')
    put(ins,'side_links')
    assert len(curve)==66*4
    z=pd.read_csv(W/'zoom_probe.csv')
    put(z.groupby([z.group.str[:2].rename('front'),'view'])[['left','right','both']].sum().reset_index(),'side_probe')
    inputs=json.loads((D/'inputs.json').read_text(encoding='utf8'))
    cached=json.loads((N/'cache_sha.json').read_text())
    features=json.loads((W/'features.json').read_text())
    for folder,hashes in [(W.parents[1],inputs),(D,cached),(W,features),(N,json.loads((N/'complete.json').read_text())['outputs'])]:
        for k,h in hashes.items():assert sha(folder/k)==h,k
    assert len(features)==474
    for f in W.glob('???/ready.json'):
        assert json.loads(f.read_text())['state']==json.loads((D/f.parent.name/'ready.json').read_text())['state']
    write(W/'complete.json',dict(main='082e4ad',inputs=len(inputs),cache=len(cached),weight_states=6,features=len(features),arms=x.arm.nunique(),records=len(x),test_sealed=True,
        outputs={p.name:sha(p) for p in W.iterdir() if p.suffix in ('.csv','.py')}))
if __name__=='__main__':main()

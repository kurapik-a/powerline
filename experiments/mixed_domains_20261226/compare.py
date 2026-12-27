from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
M=Path(__file__).resolve().parent
P=M.parent/'p0_transfer_20261226'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def ttfile(arm,s,ext):
    if arm in 'AB':return P/f"tt_{s}_{'init' if arm=='A' else 'transfer'}.{ext}"
    return M/f'tt_{s}_{arm}.{ext}'
def pct(x,y):return 100*x/y if y else np.nan
def f1(t,p,n):return pct(2*t,2*t+p+n)
def results():
    monitors=[];assoc=[];tt=[]
    for arm in 'ABCDE':
        f=M/f'{arm}_monitor.json'
        if f.exists():
            m=read(f)
            a=pd.read_csv(M/f'{arm}_assoc.csv')
            for reg,u in a.groupby('reg'):
                z=u.sum(numeric_only=True)
                assert z.links==z.same+z.cross+z.unknown
                d=dict(arm=arm,reg=reg,instance_f1=f1(z.itp,z.ifp,z['ifn']),tp=z.itp,fp=z.ifp,fn=z['ifn'],same=z.same,cross=z.cross,unknown=z.unknown,
                       unknown_pct=pct(z.unknown,z.links),cwsr=pct(z.cross,z.same+z.cross),edge_f1=f1(z.tp,z.fp,z.fn),recovery=pct(z.recovered,z.cuts))
                assoc.append(d)
                if reg=='val':
                    v={k:x for k,x in m.items() if not isinstance(x,dict)}
                    v.update({k.split('_')[1] if k.startswith('snow') else k:x for k,x in m['empty'].items()})
                    v.update({next(k for k in ['1854','063014','031501','020214'] if k in i):r for i,r in m['targets'].items()})
                    monitors.append(dict(**d,**v))
        for s in ['val','test']:
            f=ttfile(arm,s,'json')
            if f.exists():tt.append(dict(arm=arm,split=s,**read(f)))
    return pd.DataFrame(monitors),pd.DataFrame(assoc),pd.DataFrame(tt)
def save_tables():
    mon,a,t=results()
    for df,n in [(mon,'monitor'),(a,'association'),(t,'ttpla')]:
        df.round(4).to_csv(M/(n+'.csv'),index=False,encoding='utf-8-sig')
    print(mon[['arm','f1_2','f1_4','short_recall4','complete','instance_f1','same','cross','unknown','cwsr']].round(2).to_string(index=False))
    print(t[['arm','split','skel_f1_4','bright','dark','IoU','segmAP','bboxAP']].round(2).to_string(index=False))
def boot():
    rng=np.random.default_rng(20261226)
    comparisons=[]
    manifest=read(P/'ttmanifest.json')
    def ratios(k,arr):
        z=arr.T
        if k=='cwsr':return 100*z[0]/np.maximum(1,z[0]+z[1])
        if k=='instance_f1':return 200*z[0]/np.maximum(1,2*z[0]+z[1]+z[2])
        return 200*z[0]*z[2]/np.maximum(1,z[0]*z[3]+z[1]*z[2])
    for metric in ['f1_4','instance_f1','cwsr','skel_f1_4']:
        split='test' if metric=='skel_f1_4' else 'val22'
        frames={}
        for arm in 'ABCDE':
            if split=='test':
                x=pd.read_csv(ttfile(arm,'test','csv'))
                assert len(x)==220 and len(set(x.id))==220
                names={int(r['key'].split('_')[0]) for r in manifest['test']}
                assert len(manifest['test'])==len(x)
                y=x[x.has_cable==1][['ms4','n_pred_pts','gr4','n_gt_skel']].copy()
                y.index=[manifest['test'][j]['key'].split('_')[0] for j in y.index]
                frames[arm]=y.groupby(level=0).sum()
            elif metric=='f1_4':
                frames[arm]=pd.read_csv(M/f'{arm}_val.csv').set_index('image_id')[['pred_correct4','pred_points','gt_covered4','gt_points']].sort_index()
            else:
                x=pd.read_csv(M/f'{arm}_assoc.csv')
                frames[arm]=x[x.reg=='val'].set_index('image')[['cross','same'] if metric=='cwsr' else ['itp','ifp','ifn']].sort_index()
            assert frames[arm].index.equals(frames['A'].index)
        n=len(frames['A'])
        w=rng.multinomial(n,[1/n]*n,size=5000)
        for x,y in [('E','D'),('C','A'),('D','A'),('E','A'),('D','B'),('E','B')]:
            a,b=frames[x].to_numpy(),frames[y].to_numpy()
            diff=ratios(metric,w@a)-ratios(metric,w@b)
            if metric=='cwsr':diff=diff[((w@a).sum(1)>0)&((w@b).sum(1)>0)]
            lo,hi=np.quantile(diff,[.025,.975])
            comparisons.append(dict(split=split,metric=metric,pair=x+'-'+y,clusters=n,delta=ratios(metric,a.sum(0))-ratios(metric,b.sum(0)),low=lo,high=hi,resamples=len(diff)))
    pd.DataFrame(comparisons).round(4).to_csv(M/'paired.csv',index=False)
if __name__=='__main__':
    save_tables()
    if (M/'B_monitor.json').exists() and (M/'tt_test_E.json').exists():boot()

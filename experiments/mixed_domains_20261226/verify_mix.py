from compare import *
from PIL import Image
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit_inputs():
    info=read(M/'inputs.json')
    assert sha(P/'transfer.pt')==info['transfer'] and sha(P/'cache/v20/fit.pkl')==info['bundle']
    assert sha(P.parent/'l4_hn_ms_v2_3seeds_20261226/seed0/fine_final.pt')==info['base']
    assert sha(P/'ttmanifest.json')==info['manifest']
    for key,folder in [('tt',P/'ttcache'),('cache',M/'cache')]:
        for name,h in info[key].items():assert sha(folder/(name+'.npy'))==h
    for arm in 'CDE':
        log=[json.loads(q) for q in (M/(arm+'.jsonl')).read_text().splitlines()]
        assert len(log)==362 and not any(t['skip'] for t in log)
        meta=read(M/(arm+'.json'));plan=read(M/(arm+'_plan.json'))
        assert meta['weight']==sha(M/(arm+'.pt'))
        assert len(plan['crops'])==len(plan['neg'])==1810 and sum(plan['neg'])==meta['inv']
        assert set(r[1] for r in plan['crops'] if r[0])==set(info['manual'])
        if arm!='C':assert sorted(r[1] for r in plan['crops'] if not r[0])==sorted(info['tt'])
        else:assert all(r[0] for r in plan['crops'])
    assert read(M/'D_plan.json')['crops']==read(M/'E_plan.json')['crops']
    assert read(M/'C_plan.json')['neg']==read(M/'E_plan.json')['neg']
def final():
    audit_inputs()
    mon,a,tt=results()
    assert len(mon)==5 and len(a)==20 and len(tt)==10
    ref=pd.read_csv(P/'ada_v20_result.csv')
    keys=['itp','ifp','ifn','same','cross','unknown','tp','fp','fn']
    c=ref[ref.reg!='ext'].set_index(['reg','i']).sort_index()
    supplemental=[]
    for arm in 'DE':
        b=read(M/f'refit_{arm}.json')
        assert b['train']==read(M/'inputs.json')['train64']
        assert b['fit']==sha(M/'cache'/('refit_'+arm)/'calibrated.pkl')
        raw=pd.read_csv(M/f'refit_{arm}.csv')
        assert raw.set_index(['reg','image']).sort_index().index.tolist()==c.index.tolist()
        for reg,g in raw.groupby('reg'):
            z=g.sum(numeric_only=True)
            supplemental.append(dict(arm=arm,reg=reg,tau=b['tau'],vis=b['vis'],instance_f1=f1(z.itp,z.ifp,z['ifn']),
                same=z.same,cross=z.cross,unknown=z.unknown,cwsr=pct(z.cross,z.same+z.cross),edge_f1=f1(z.tp,z.fp,z.fn)))
    pd.DataFrame(supplemental).round(4).to_csv(M/'refit_summary.csv',index=False)
    for arm in 'ABCDE':
        q=pd.read_csv(M/f'{arm}_assoc.csv').set_index(['reg','image']).sort_index()
        assert q.index.to_list()==c.index.to_list()
        if arm=='A':assert (c[keys].values==q[keys].values).all()
        links=pd.read_csv(M/f'{arm}_links.csv')
        assert len(links)==int(q.links.sum())
        assert (links.label=='cross').sum()==q.cross.sum()
        for s,n in [('test',220),('val',109)]:
            r=pd.read_csv(ttfile(arm,s,'csv'))
            assert len(r)==r.id.nunique()==n
            k=['id','has_cable','n_gt_skel','bright','dark']
            assert r[k].equals(pd.read_csv(ttfile('A',s,'csv'))[k])
            assert len(read(P/'ttmanifest.json')[s])==n
            assert [int(row['key'].split('_')[0]) for row in read(P/'ttmanifest.json')[s]]==[int(x.split('_')[0]) for x in (P/(s+'.txt')).read_text().splitlines()]
    for arm,name in [('A','v20'),('B','transfer')]:
        ref=pd.read_csv(P/'retention.csv').set_index('name').loc[name]
        assert all(round(float(mon.set_index('arm').loc[arm,k]),2)==ref[k] for k in ['f1_2','f1_4','short_recall4'])
    for s,n in [('val22',22),('tt_val109',109)]:
        paths=list((M/'visuals'/s).glob('*.jpg'))
        assert len(paths)==n
        for f in paths:
            with Image.open(f) as im:im.verify()
    fs=[f for f in M.iterdir() if f.is_file() and f.name not in ['checksums.json','complete.json']]
    fs+=list((M/'visuals').glob('*/*.jpg'))
    fs+=[P/f for f in ['ttfit.py','tteval.py','adaptive.py','links.py','risk.py','junction.py','paired_eval.py','inputs.py','ttdata.py','ttmanifest.json','train.txt','test.txt','val.txt']]
    fs+=[ttfile(a,s,x) for a in 'AB' for s in ['val','test'] for x in ['csv','json']]
    write=lambda f,r:(M/f).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    write('checksums.json',{str(p.relative_to(M.parents[1])):sha(p) for p in fs})
    record=dict(commit='a6ac76d',seed=0,arms='ABCDE',reused='AB',new_steps=1086,skipped=0,private_test14='sealed',paired=True,monitor=22,m4a=57,ttpla=[905,109,220],views=131,hashes=len(fs),sha=sha(M/'checksums.json'))
    write('complete.json',record)
    print(record)
if __name__=='__main__':final()

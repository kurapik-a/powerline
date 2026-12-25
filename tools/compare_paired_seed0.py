"""Offline validation only. Re-score frozen Seed 0 predictions and verify the paired logs."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from reeval_b0_full import BASE, EXP, extra, ig, integrity_summary, length, read, rows, score_image, sha, write
from b0_freeze import state_digest, torch

RUN = EXP/'paired_B123_seed0_20261224'
VAL = EXP/'b0_full_reeval_20261224'
B0 = BASE/'seed0/full_mask'
ARMS = {'B0-Full': B0, **{a: RUN/a for a in ('B1','B2','B3')}}

def logs(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]

def audit(ids):
    plan=read(RUN/'plan.json')
    completed=read(RUN/'complete.json')
    assert completed['arms']==plan['arms']==list(ARMS)[1:] and completed['seed']==0
    for field,p in [('val',VAL/'manifest.csv'),('pool',BASE/'manifest.json'),
                    ('pretrain',B0/'pretrain_history.jsonl'),('fine',B0/'fine_history.jsonl'),
                    ('v2',EXP/'wire_continuous_20261220/supervision.csv')]:
        assert plan[field+'_sha']==sha(p)
    train=rows(RUN/'train.csv')
    for r in train:
        assert r['split']=='train' and r['status']=='通过' and sha(RUN/'train'/(r['image']+'.json'))==r['sha']
    crops=read(RUN/'crops.json')
    weak=logs(B0/'pretrain_history.jsonl')
    fine=logs(B0/'fine_history.jsonl')
    pool={x['image_id'] for x in read(BASE/'manifest.json')['pool']}
    manual={x['image'] for x in train}
    assert len(pool)==1492 and len(manual)==len(train)==64 and manual<=pool and not pool & ids
    for stage,ref,group in [('weak',weak,pool),('fine',fine,manual)]:
        assert crops[stage]==[r['inputs'] for r in ref]
        assert all(len(ep)==len(group) and {s['image_id'] for s in ep}==group for ep in crops[stage])
    init=read(B0/'train_summary.json')['initial_state_sha256']
    record=[]
    for arm,folder in ARMS.items():
        info=read(folder/'train_summary.json')
        historical=folder==B0
        if not historical:
            assert info['initial']==init and info['plan_sha']==sha(RUN/'crops.json')
            assert info['seed']==0 and info['arm']==arm
            assert info['steps']==[935,800,800] and info['skips']==completed['skips'][arm]==[0,0,0]
        item=dict(arm=arm,initial=init)
        for p,ref in enumerate([weak,fine[:100],fine[100:]]):
            log=ref if historical else logs(folder/f'phase{p}.jsonl')
            assert [(x['epoch'],x['inputs']) for x in log]==[(x['epoch'],x['inputs']) for x in ref]
            steps=[s for ep in log for s in ep.get('updates',ep.get('steps'))]
            assert len(steps)==[935,800,800][p] and not any(s['skipped'] for s in steps)
            if not p:
                orig=[s for ep in weak for s in ep['updates']]
                item['first_different_update_vs_B0']=next((j for j,(s,t) in enumerate(zip(steps,orig),1) if s!=t),'')
            name=f'fine_phase{p}' if p else 'pretrain'
            item[name]=state_digest(torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True))
        assert item['fine_phase2']==info['final_state_sha256' if historical else 'final']
        record.append(item)
    print('B1 first differing loss or norm',record[1]['first_different_update_vs_B0'],flush=True)
    return record

def compare(out):
    manifest=rows(VAL/'manifest.csv')
    ids={r['image'] for r in manifest}
    assert len(ids)==len(manifest)==22
    tables={'audit':audit(ids),'predictions':[],'detection':[],'integrity':[],'per_image':[],
            'short':[],'fragments':[],'endpoints':[],'paired':[]}
    ends={}; complete={}
    for arm,folder in ARMS.items():
        data=[]; arc=0.; regions={}
        ig.fragments=[]; ig.images=[]; ig.endpoints=[]; ig.branches=[]
        path=folder/'val/predictions'
        assert {p.stem for p in path.glob('*.json')}==ids
        saved={r['image_id']:r for r in read(folder/'val/rows.json')}
        assert set(saved)==ids
        for r in manifest:
            i=r['image']
            label=VAL/'new'/(i+'.json')
            pred=path/(i+'.json')
            assert sha(label)==r['new_sha'] and r['status']=='通过'
            if folder==B0:assert sha(pred)==r['seed0_sha']
            tables['predictions'].append(dict(arm=arm,image=i,sha=sha(pred)))
            d=read(label); ps=read(pred)
            assert d['image_id']==i and d['split']=='val'
            row,reg=score_image(d,ps)
            if folder!=B0:
                for k,v in row.items():
                    if k=='fragments':
                        assert len(v)==len(saved[i][k])
                        for a,b in zip(v,saved[i][k]):assert all(b[key]==val for key,val in a.items())
                    else:assert saved[i][k]==v,(arm,i,k)
            data.append(row); regions.update(reg)
            if not d['instances']:arc+=sum(length(np.asarray(p)) for p in ps)
            elif '032001' not in i:
                with patch.object(ig,'pred',return_value=ps):ig.evaluate(d,0)
            for f in row['fragments']:
                if f['length_px']<120:
                    ins=d['instances'][f['instance']]
                    tables['short'].append(dict(arm=arm,image=i,id=ins['instance_id'],**f,recall4=f['covered4']/f['points']))
        a=dict(**extra(data),empty_arc_length_px=arc,**regions)
        b=integrity_summary(0)
        if folder==B0:
            for k,res in [('detection',a),('integrity',b)]:
                old=next(x for x in rows(VAL/(k+'.csv')) if x['version']=='new' and x['seed']=='0')
                for key,v in res.items():assert abs(float(old[key])-v)<1e-8,key
        else:
            scores=read(folder/'final_summary.json')
            for k,v in {**scores,**scores['focused']}.items():
                if isinstance(v,(float,int)):assert abs(v-a[k])<1e-8,k
        sub=extra([r for r in data if not r['image_id'].startswith('1854_')])
        a.update({'except1854_'+k:v for k,v in sub.items() if k.startswith('short_')})
        for name,key in [('detection',a),('integrity',b)]:tables[name].append(dict(arm=arm,**key))
        for name,values in [('per_image',ig.images),('fragments',ig.fragments),('endpoints',ig.endpoints)]:
            tables[name].extend(dict(arm=arm,**x) for x in values)
        ends[arm]={(e['image'],e['i'],e['j'],e['side']):e['error'] for e in ig.endpoints}
        complete[arm]={(f['image'],f['i']) for f in ig.fragments}-{(f['image'],f['i']) for f in ig.fragments if f['best']<.9}
        assert len(complete[arm])==b['complete'] and len(ends[arm])==b['matched']
        print(arm,a['short_recall4'],a['except1854_short_recall4'],b,flush=True)
    common=set.intersection(*(set(x) for x in ends.values()))
    for arm in ARMS:
        err=np.array([ends[arm][k] for k in common])
        pairs=dict(common_n=len(err),median=np.median(err),p90=np.percentile(err,90),hit=int(sum(err<=4)))
        for ref in ('B0-Full','B1','B2'):
            pairs['gained_vs_'+ref]=len(complete[arm]-complete[ref])
            pairs['lost_vs_'+ref]=len(complete[ref]-complete[arm])
        tables['paired'].append(dict(arm=arm,**pairs))
    out.mkdir(exist_ok=False)
    for name,table in tables.items():write(out/(name+'.csv'),table)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O for verification')
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=RUN/'comparison')
    compare(parser.parse_args().out)

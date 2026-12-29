from pathlib import Path
import hashlib,json,math,csv,zipfile
import numpy as np
from PIL import Image
M=Path(__file__).resolve().parent;E=M.parent
P=E/'p0_transfer_20261226';A=E/'pre_unseal_benchmarks_20261227'
D=E/'mixed_domains_v2_20261226/D1_long_anchor'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def write(f,obj):f.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
def csvread(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def table(f,rows):
    with f.open('w',newline='',encoding='utf-8-sig') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def exact(rows):
    cab=[r for r in rows if int(r['has_cable'])]
    tot=lambda col:sum(int(r[col]) for r in cab)
    p=tot('ms4')/max(1,tot('n_pred_pts'));r=tot('gr4')/tot('n_gt_skel')
    return 200*p*r/max(1e-9,p+r),100*sum(int(r['inter']) for r in rows)/sum(int(r['union']) for r in rows)
def audit():
    manifest=read(P/'ttmanifest.json');snap={}
    assert sha(A/'checksums.json')==read(A/'complete.json')['checksums_sha256']
    for sp,n in [('train',905),('val',109),('test',220)]:
        rr=manifest[sp]
        assert len(rr)==n and [r['key'] for r in rr]==[Path(s).stem for s in (P/(sp+'.txt')).read_text().splitlines()]
        for r in rr:snap[r['key']]=sha(P/'ttcache'/(r['key']+'.npy'))
    assert len(snap)==1234
    write(M/'cache_hashes.json',snap)
    assert zipfile.ZipFile(M/'vendor/yolact.zip').comment.decode()=='902073d414728280b496c5f0a59a8e8285b3c13c'
    plan=read(M/'plan.json')
    for j in [0,905]:assert sorted(x[0] for x in plan[j:j+905])==list(range(905))
    out=[]
    def push(arm,sp,z,method,params,seeds):
        out.append(dict(model=arm,split=sp,source=method,params_M=params,seed=seeds,**{k:round(float(z[k]),5) if k in z else '' for k in ['skel_f1_4','IoU','pixel_F1','segmAP','segmAP50','bboxAP','bboxAP50','empty_fp_arc_864']}))
    for r in csvread(A/'public_baselines_ttpla.csv'):
        push(r['arch'],r['split'],r,'semantic_to_instance',r['params_M'],'0')
    for arm in ['seg','mask','yolact']:
        d=M/arm;meta=read(d/'train.json')
        assert sha(d/'final.pt')==meta['weight'] and sha(M/'run.py')==meta['source'] and sha(M/'plan.json')==meta['plan']
        log=[json.loads(l) for l in (d/'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in log]==list(range(1,363))
        assert all(not r['skip'] and math.isfinite(r['loss']) for r in log)
        for sp in ('val','test'):
            z=read(d/(sp+'.json'));rows=csvread(d/(sp+'.csv'));ref=csvread(D/'seed0'/('tt_'+sp+'.csv'))
            assert len(rows)==len(ref)==len(manifest[sp])==z['n_images']
            assert z['GT']==(832 if sp=='val' else 1968)
            for r,r0,q in zip(rows,ref,manifest[sp]):
                assert r['key']==q['key']
                for k in ['id','key','has_cable','n_gt_skel','bright','dark']:assert r[k]==r0[k]
                with Image.open(M/'pred'/arm/(q['key']+'.png')) as im:
                    assert im.size==(864,486)
                    im.verify()
            f1,iou=exact(rows)
            assert abs(z['skel_f1_4']-f1)<.0051 and abs(z['IoU']-iou)<.0001
            assert z['boxes']==sum(int(r['n_boxes']) for r in rows)
            assert z['masks']==sum(int(r['n_masks']) for r in rows)
            push(arm,sp,z,'semantic_to_instance' if arm=='seg' else 'native',round(meta['params']/1e6,3),'0')
    for r in csvread(A/'d1_ttpla_assoc_per_seed.csv'):
        if r['seed']!='0':continue
        if r['mode']=='raw_trace':r.update(IoU=read(D/'seed0'/('tt_'+r['split']+'.json'))['IoU'])
        push('D1',r['split'],r,r['mode'],13.53,'0')
    for r in csvread(A/'d1_vs_d4b_ttpla_assoc_summary.csv'):
        if r['arm']!='D1_long_anchor' or r['mode'].startswith('delta'):continue
        z={k.removesuffix('_mean'):v for k,v in r.items() if k.endswith('_mean')}
        if r['mode']=='raw_trace':z['IoU']=np.mean([read(D/f'seed{i}'/('tt_'+r['split']+'.json'))['IoU'] for i in range(3)])
        push('D1',r['split'],z,r['mode'],13.53,'mean012')
    table(M/'comparison.csv',out)
    files=[f for f in M.rglob('*') if f.is_file() and 'vendor' not in f.parts and f.name not in ('checksums.json','complete.json')]
    files+=[M/'vendor/yolact.zip',A/'public_baselines_ttpla.csv',A/'d1_ttpla_assoc_per_seed.csv',A/'d1_vs_d4b_ttpla_assoc_summary.csv',A/'run_public_baselines.py',P/'ttmanifest.json',P/'ttdata.py']
    files+=[E.parent/'_external_datasets'/('ttpla_'+sp)/('annotations.json' if sp=='test' else 'records.json') for sp in manifest]
    write(M/'checksums.json',{f.relative_to(E.parent).as_posix():sha(f) for f in files})
    rec=dict(commit='0be3e10',seed=0,arms=['seg','mask','yolact'],steps=1086,skips=0,split=[905,109,220],verified_maps=987,private14='sealed',hashes=len(files),sha256=sha(M/'checksums.json'))
    write(M/'complete.json',rec);print(rec)
if __name__=='__main__':audit()


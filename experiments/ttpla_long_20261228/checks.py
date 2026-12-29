"""Verify the original experiment, label cache, continuation and locked results."""
import hashlib, math, json, sys, statistics
import grid as g
from grid import B,L,E,P,C,read,dump,csvload,savecsv
from datetime import datetime

def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        for b in iter(lambda:fp.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify_inputs():
    src=read(B/'checksums.json')
    assert sha(B/'checksums.json')==read(B/'complete.json')['sha256']
    for k,h in src.items():
        assert sha(E.parent/k)==h,k
    manifest=read(P/'ttmanifest.json')
    sums=read(B/'cache_hashes.json')
    assert len(sums)==1234
    for sp,n,u in [('train',905,903),('val',109,109),('test',220,220)]:
        items=manifest[sp]
        assert len(items)==n and len({r['sha'] for r in items})==u
        for r in items:
            k=r['key']
            assert sums[k]==sha(C/(k+'.npy')),k
    assert len({r['sha'] for rows in manifest.values() for r in rows})==1232
    seq=read(B/'plan.json')+read(L/'plan.json')
    assert len(seq)==12*905
    for j in range(0,len(seq),905):
        assert sorted(z[0] for z in seq[j:j+905])==list(range(905))
    for i,y,x,h,v in seq:
        assert 0<=y<=102 and 0<=x<=480 and isinstance(h,bool) and isinstance(v,bool)
    vendor={f.relative_to(B).as_posix():sha(f) for f in (B/'vendor/yolact-master').rglob('*.py')}
    data=dict(base=sha(B/'checksums.json'),n_base=len(src),manifest=sha(P/'ttmanifest.json'),n_cache=len(sums),
              cache=sha(B/'cache_hashes.json'),plan=sha(L/'plan.json'),vendor=vendor)
    f=L/'inputs.json'
    if f.exists():assert read(f)==data
    else:dump(f,data)
    print('Verified',len(src),'historical files,',len(sums),'caches,',len(vendor),'YOLACT sources,',len(seq),'crops')

def verify_train():
    result=[]
    for a in g.ARMS:
        d=L/a
        meta=read(d/'train.json')
        src=read(B/a/'train.json')
        assert src['plan']==sha(B/'plan.json') and src['seed']==meta['seed']==0 and src['rates']==meta['rates']
        assert src['weight']==meta['init']==sha(B/a/'final.pt')
        assert src['source']==meta['base']==sha(B/'run.py') and meta['source']==sha(L/'extend.py')
        assert meta['plan']==sha(L/'plan.json') and meta['steps']==1810 and meta['skip']==0
        assert meta['saved']==read(d/'saved.json')=={str(ep):sha(g.path(a,ep)) for ep in g.EPOCHS[1:]}
        logs=[json.loads(r) for p in [B/a,d] for r in (p/'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in logs]==list(range(1,2173))
        assert all(not r['skip'] and math.isfinite(r['loss']) for r in logs)
        for ep in range(1,13):
            chunk=logs[(ep-1)*181:ep*181]
            assert all(r.get('epoch',ep)==ep for r in chunk)
            result.append(dict(arm=a,epoch=ep,loss=statistics.mean(r['loss'] for r in chunk),steps=len(chunk)))
    savecsv(L/'training_loss.csv',result)

def f1(rows):
    col=lambda k:sum(int(r[k]) for r in rows if int(r['has_cable']))
    p=col('ms4')/max(1,col('n_pred_pts'))
    r=col('gr4')/col('n_gt_skel')
    return 200*p*r/max(1e-9,p+r)

def verify_results():
    f=L/'freeze.json';att=read(f)
    assert all(sha(L/k)==h for k,h in att['source'].items())
    count=0
    for a in g.ARMS:
        d=L/a
        cfg=att['arms'][a]
        assert cfg['curve']==sha(d/'curve.csv') and cfg['grid']==sha(d/'grid.csv')
        sweep=[]
        for ep in g.EPOCHS:
            rows=csvload(d/f'val_{ep:02}.csv')
            rr=read(d/f'grid_{ep:02}.json')
            assert len(rr)==len(g.points(a)) and len(rows)==109*len(rr)
            sweep+=rr
            for j,r in enumerate(rr):
                part=rows[j*109:(j+1)*109]
                assert [u['key'] for u in part]==[u['key'] for u in read(P/'ttmanifest.json')['val']]
                assert all(float(u['score'])==r['score'] and float(u['pixel'])==r['pixel'] for u in part)
                assert abs(f1(part)-r['f1'])<1e-6
                assert abs(100*sum(int(u['inter']) for u in part)/sum(int(u['union']) for u in part)-r['iou'])<1e-6
                count+=1
        for tag in ['short','selected']:
            c=cfg[tag];ep=c['epoch']
            same=[u for u in sweep if u['epoch']==ep]
            top=g.choose(same if tag=='short' else sweep,'f1')
            iou=g.choose(same,'iou')
            assert all(c[k]==top[k] for k in ['epoch','score','pixel','f1'])
            assert c['iou_score']==iou['score'] and c['iou_pixel']==iou['pixel']
            z=read(d/(tag+'.json'))
            assert z['weight']==c['weight']==sha(g.path(a,ep)) and z['lock']==sha(f)
            assert datetime.fromisoformat(z['created'])>=datetime.fromisoformat(att['created'])
            assert z['ap']['GT']==1968
            for kind in ['default','calibrated']:
                rows=csvload(d/f'{tag}_{kind}.csv')
                ref=csvload(B/a/'test.csv')
                assert len(rows)==220 and all((r['id'],r['key'],r['n_gt_skel'])==(t['id'],t['key'],t['n_gt_skel']) for r,t in zip(rows,ref))
                t=z[kind]
                assert abs(f1(rows)-t['skel_f1_4'])<=.00501
                assert abs(100*sum(int(r['inter']) for r in rows)/sum(int(r['union']) for r in rows)-t['IoU'])<1e-6
                if ep!=2:
                    for k in ['masks','boxes']:assert sum(int(r['n_'+k]) for r in rows)==z['ap'][k]
                if tag=='short' and kind=='default':
                    for k in ['ms4','gr4','n_pred_pts','inter','union']:assert [r[k] for r in ref]==[r[k] for r in rows],(a,k)
    assert count==264
    return count

def finish():
    verify_inputs()
    verify_train()
    count=verify_results()
    for k in ['comparison.csv','paired.csv','实验报告.md','curves.svg']:assert (L/k).exists()
    files={p.relative_to(L).as_posix():sha(p) for p in sorted(L.rglob('*')) if p.is_file() and not {'cache','__pycache__'}.intersection(p.relative_to(L).parts) and p.name not in ['complete.json','checksums.json']}
    dump(L/'checksums.json',files)
    dump(L/'complete.json',dict(commit='0be3e10',seed=0,split=[905,109,220],arms=g.ARMS,
          additional_steps=5430,total_steps=6516,skips=0,grid_points=count,val_rows=count*109,
          lock=sha(L/'freeze.json'),hashes=len(files),sha256=sha(L/'checksums.json'),private14='untouched'))
    print('Verified',len(files),'files,',count,'validation points and 12 test tables')

if __name__=='__main__':
    {'inputs':verify_inputs,'train':verify_train,'finish':finish}[sys.argv[1]]()


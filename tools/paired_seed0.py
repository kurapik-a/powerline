"""B1/B2/B3 Seed 0. Explicit --run, current per-version approval and frozen crops required."""
import sys, sqlite3, json, csv, shutil, hashlib, math, time, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'PowerLine-Curve-Detection'
sys.path.insert(0,str(SRC))
from wire_audit import sha, read, dump, ids, write, voc, m
from wire_diagnose import rows
EX=ROOT/'experiments'
DB=ROOT/'review_records_v1'
BASE=EX/'fullmask_reviewed_v1'
B0=BASE/'seed0/full_mask'
VAL=EX/'b0_full_reeval_20261224'
V2=EX/'wire_continuous_20261220'
V1=EX/'wire_clean_20261219'
OUT=EX/'paired_B123_seed0_20261224'
ARMS=('B1','B2','B3')

def approvals():
    db=sqlite3.connect((DB/'reviews.sqlite3').as_uri()+'?mode=ro',uri=True)
    db.execute('BEGIN')
    def latest(table):
        return {k:json.loads(b) for k,b in db.execute('select k,body from '+table+' order by rowid')}
    rec,ed=latest('journal'),latest('edits')
    db.close()
    result={};pending=[]
    for i in sorted(ids(m/'train.txt')):
        key='fine-'+i
        a=rec.get(key,{});b=ed.get(key,{})
        original=m/'labels_train_val'/(i+'.json')
        p=DB/b['file'] if b else original
        if b:assert p.resolve().is_relative_to((DB/'revisions/fine/train'/i).resolve())
        if a.get('status')!='通过' or a.get('labelVersion')!=b.get('id'):
            pending.append(i)
        assert a.get('sha')==sha(original)
        doc=read(p)
        assert doc['image_id']==i and doc['split']=='train' and not doc.get('unknown_or_ignored_regions')
        result[i]=dict(image=i,split='train',path=str(p.relative_to(ROOT)),sha=sha(p),
                       revision=b.get('id','original'),status=a.get('status'),confirmed=a.get('updated'))
    assert len(result)==64
    return result,pending

def plans():
    def get(name):
        with (B0/(name+'_history.jsonl')).open(encoding='utf8') as f:
            return [json.loads(line)['inputs'] for line in f]
    weak,fine=get('pretrain'),get('fine')
    assert len(weak)==5 and len(fine)==200
    for a,group in [(weak,ids(voc/'ImageSets/Segmentation/train.txt')),(fine,ids(m/'train.txt'))]:
        assert all(len(x)==len(group) and {p['image_id'] for p in x}==group for x in a)
    h=hashlib.sha256()
    for epoch in fine:h.update(json.dumps(epoch,sort_keys=True).encode())
    assert h.hexdigest()==read(B0/'train_summary.json')['fine_plan_sha256']
    return weak,fine

def check():
    train,pending=approvals()
    pool={r['image_id']:r for r in read(BASE/'manifest.json')['pool']}
    assert len(pool)==1492 and set(pool)==ids(voc/'ImageSets/Segmentation/train.txt') and train.keys()<=pool.keys()
    val=rows(VAL/'manifest.csv')
    assert len(val)==22 and {r['image'] for r in val}==ids(m/'val.txt') and not set(pool)&ids(m/'val.txt')
    for x in val:
        assert x['status']=='通过' and sha(VAL/'new'/(x['image']+'.json'))==x['new_sha']
    weak,fine=plans()
    for r in weak[0]:
        x=pool[r['image_id']]
        assert r['weight']==(.5 if x['mask_conflict'] and not x['reviewed'] else 1.)
    sup=rows(V2/'supervision.csv')
    assert len(sup)==len(pool) and {r['image'] for r in sup}==pool.keys()
    for r in sup:
        i=r['image'];x=pool[i]
        assert sha(Path(x['mask_path']))==x['mask_sha256']==r['mask_sha']
        assert sha(Path(x['image_path']))==x['image_sha256']==r['image_sha']
        assert sha(V2/'weak_targets'/(i+'.npz'))==r['target_sha']
        assert sha(V2/'centerlines'/(i+'.json'))==r['vector_sha']
        for suffix in ('_heat.npy','_valid.npy'):assert (BASE/'weak_targets'/(i+suffix)).is_file()
    for x in rows(V2/'shared_summary.csv'):
        if x['ignore_sha']:assert sha(V2/'ignore_shared'/(x['image']+'.png'))==x['ignore_sha']
    print('Checked 1492 weak, 64 fine, 22 frozen val, 7460 + 12800 paired crops. Pending:',pending,flush=True)
    return train,pending,pool,val,weak,fine

def refresh(train):
    """Only recompute V2 targets whose reference changed after the V2 export."""
    import wire_v2,wire_conflict
    from continuous_targets import heatmap
    import numpy as np
    delta=OUT/'updated_targets'
    before={r['image']:r for r in rows(V1/'fine86.csv') if r['split']=='train'}
    v1={x['image']:x for x in rows(V1/'clean_train/release.csv')}
    changed=[i for i in train if train[i]['sha']!=before[i]['sha']]
    if not changed:return changed
    for sub in ('weak_targets','centerlines','ignore_shared'):(delta/sub).mkdir(parents=True)
    wire_v2.dest=wire_conflict.dest=delta
    sup=[];shared=[]
    for i in changed:
        f=train[i];r=v1[i]
        result,_,_=wire_v2.process(r,f,True)
        doc=read(delta/'centerlines'/(i+'.json'))
        paths=[np.array(a['xy'],float) for a in doc['paths']]
        heat=heatmap(paths,doc['height'],doc['width'])
        valid=np.load(BASE/'weak_targets'/(i+'_valid.npy'))
        file=delta/'weak_targets'/(i+'.npz')
        np.savez_compressed(file,heat=heat,valid=valid)
        x=next(a for a in rows(V2/'supervision.csv') if a['image']==i)
        x.update(target_sha=sha(file),vector_sha=result['vector_sha'],max_heat=float(heat.max()),positive_pixels=int((heat>.8).sum()))
        sup.append(x)
        if result['reference']:
            _,b=wire_conflict.screen(r,f)
            shared.append(dict(image=i,ignore_sha=b['ignore_sha']))
        else:shared.append(dict(image=i,ignore_sha=''))
    write(delta/'supervision.csv',sup);write(delta/'shared_summary.csv',shared)
    return changed

def patch(target,spec,fm):
    x,y,w,h=spec['crop']
    a=target['heat']
    assert (h,w)==(min(256,a.shape[0]-y),min(256,a.shape[1]-x)) and min(x,y)>=0
    z=fm.crop_at(target,x,y);z['crop']=spec['crop']
    return z

def run_arm(arm,docs,store,pool,weak,fine,changed,fm):
    from continuous_targets import ContinuousWeakStore
    torch=fm.torch
    folder=OUT/arm;folder.mkdir()
    reader=ContinuousWeakStore(V2,ignore_shared=arm=='B3')
    other=ContinuousWeakStore(OUT/'updated_targets',ignore_shared=arm=='B3') if changed else None
    def weak_target(i):
        if arm!='B1':return (other if i in changed else reader).get(pool[i])
        return dict(rgb=fm.np.array(fm.Image.open(pool[i]['image_path']).convert('RGB')),
                    heat=fm.np.load(BASE/'weak_targets'/(i+'_heat.npy')),
                    valid=fm.np.load(BASE/'weak_targets'/(i+'_valid.npy')))
    fm.set_seed(0)
    model=fm.LocalDetector(True).cuda()
    init=fm.state_digest(model.state_dict())
    assert init==read(B0/'train_summary.json')['initial_state_sha256']
    started=time.time()
    manual={x['image_id']:x for x in docs['train']}
    steps=[0,0,0];skips=[0,0,0]
    for phase,plan in enumerate((weak,fine[:100],fine[100:])):
        if phase:fm.set_seed(0)
        opt=fm.optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        with (folder/f'phase{phase}.jsonl').open('x',encoding='utf8') as log:
            for ep,specs in enumerate(plan,1):
                factor=min(1,ep/(5 if phase else 1))*(.1+.9*.5*(1+math.cos(math.pi*(ep-1)/len(plan))))
                for g,lr in zip(opt.param_groups,[5e-5,5e-4]):g['lr']=lr*factor
                stats=[]
                for start in range(0,len(specs),8):
                    batch=specs[start:start+8]
                    pp=[]
                    for spec in batch:
                        i=spec['image_id']
                        t=store.get(manual[i]) if phase else weak_target(i)
                        pp.append(patch(t,spec,fm))
                    weights=None if phase else [v['weight'] for v in batch]
                    st=fm.update(model,opt,scaler,pp,not phase,weights)
                    steps[phase]+=1;skips[phase]+=int(st['skipped']);stats.append(st)
                log.write(json.dumps(dict(epoch=ep,steps=stats,inputs=specs))+'\n');log.flush()
                if not phase or ep%25==0:print(arm,phase,ep,steps,skips,flush=True)
        torch.save(model.state_dict(),folder/('pretrain.pt' if not phase else f'fine_phase{phase}.pt'))
        if arm=='B1' and not phase:
            old=torch.load(B0/'pretrain.pt',weights_only=True,map_location='cpu')
            print('B1 pretrain matches B0',fm.state_digest(old)==fm.state_digest(model.state_dict()),flush=True)
    assert steps==[935,800,800]
    info=dict(seed=0,arm=arm,steps=steps,skips=skips,seconds=time.time()-started,initial=init,
              final=fm.state_digest(model.state_dict()),plan_sha=sha(OUT/'crops.json'))
    dump(folder/'train_summary.json',info)
    score=fm.evaluate(model,docs['val'],store,folder/'val')
    score['focused']=fm.extra_metrics(folder/'val')
    dump(folder/'final_summary.json',score)
    print('FINISHED',arm,score['short_recall4'],score['f1_4'],flush=True)
    del model,opt
    torch.cuda.empty_cache()

def main(run):
    if not __debug__:raise RuntimeError('Assertions required')
    train,pending,pool,val,weak,fine=check()
    if not run:return
    if pending:raise SystemExit('Pending review, training blocked')
    import fullmask_run as fm
    if not fm.torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    assert approvals()==(train,[])
    OUT.mkdir()
    (OUT/'train').mkdir();(OUT/'source').mkdir()
    for src in [*SRC.glob('*.py'),*Path(__file__).parent.glob('wire_*.py'),Path(__file__)]:
        shutil.copyfile(src,OUT/'source'/src.name)
    docs=dict(train=[],val=[read(VAL/'new'/(x['image']+'.json')) for x in val])
    for i,x in train.items():
        path=OUT/'train'/(i+'.json')
        shutil.copyfile(ROOT/x['path'],path)
        assert sha(path)==x['sha']
        docs['train'].append(read(path))
    write(OUT/'train.csv',list(train.values()))
    dump(OUT/'crops.json',dict(weak=weak,fine=fine))
    changed=refresh(train)
    dump(OUT/'plan.json',dict(arms=ARMS,seed=0,refresh=changed,val_sha=sha(VAL/'manifest.csv'),
        pool_sha=sha(BASE/'manifest.json'),pretrain_sha=sha(B0/'pretrain_history.jsonl'),
        fine_sha=sha(B0/'fine_history.jsonl'),v2_sha=sha(V2/'supervision.csv')))
    store=fm.LocalStore(docs,OUT/'manual_cache')
    for arm in ARMS:
        assert approvals()==(train,[])
        run_arm(arm,docs,store,pool,weak,fine,changed,fm)
    assert approvals()==(train,[])
    dump(OUT/'complete.json',dict(seed=0,arms=ARMS,skips={a:read(OUT/a/'train_summary.json')['skips'] for a in ARMS}))
    print('COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    main(parser.parse_args().run)

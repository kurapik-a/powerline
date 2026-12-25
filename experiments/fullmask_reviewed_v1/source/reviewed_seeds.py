"""Reviewed train-only mask selection and paired seed runs."""
import fullmask_run as fm
from pathlib import Path
import shutil, statistics, sys
from mask_pool_audit import OUT as old, VOC, read
from data import sha256
from local_run import dump

out = old.parent/'fullmask_reviewed_v1'
review = old/'标签冲突14处复核'
record = review/'标签冲突14处_确认记录.json'
arms = ['full_mask','small_mask_control']
seeds = [0,1,2]

def verify(rows):
    assert fm.protected_hashes()==read(old/'protected_before.json')
    for p,h in read(review/'原标签完整性核对.json')['source_files'].items():
        assert sha256(p)==h,p
    for r in rows:
        for k in ['image','mask']:
            assert sha256(r[k+'_path'])==r[k+'_sha256'],r['image_id']

def prepare():
    rows=read(old/'audit_rows.json')
    verify(rows)
    train,val,test=[set((VOC/f'ImageSets/Segmentation/{s}.txt').read_text(encoding='utf-8-sig').split()) for s in ['train','val','test']]
    assert (len(train),len(val),len(test),len(train|val|test))==(1492,320,320,2132)
    by_id={r['image_id']:r for r in rows}
    assert len(rows)==1492 and set(by_id)==train and all(r['split']=='train' and r['decode_valid'] for r in rows)
    assert {r['image_id'] for r in rows if r['empty']}=={'20240520_092900_1_0_2_1','20_20240518_210214_2_0_2_1','snow_164_2_1'}
    items=read(record)['items']
    index=read(review/'复核清单.json')
    assert len(index)==len(items)==len({i['image_id'] for i in items})==14
    for i,j in zip(items,index):
        assert all(i[k]==j[k] for k in ('number','image_id','source_A','source_B'))
        r=by_id[i['image_id']]
        assert r['mask_conflict'] and r['mask_path']==i['source_A']
        choice='B' if i['number'] in (10,12,13) else 'A'
        assert i['decision']=={'B':'B备份版更合适','A':'A当前版更合适'}[choice]
        path=i['source_'+choice]
        mask=fm.np.array(fm.Image.open(path))
        assert mask.shape==(r['height'],r['width']) and set(fm.np.unique(mask))=={0,1}
        r.update(reviewed=choice,mask_path=path,mask_sha256=sha256(path))
    assert sum(r['mask_conflict'] and 'reviewed' not in r for r in rows)==93
    docs,_=fm.load_documents()
    ids={d['image_id'] for d in docs['train']}
    assert len(ids)==64 and ids<=train and len(docs['val'])==22 and all(d['image_id'] in val for d in docs['val'])
    small=[r for r in rows if r['image_id'] in ids]
    manifest=dict(seeds=seeds,control_ids=sorted(ids),review_sha256=sha256(record),plan=sha256(out/'实验方案.md'),
                  sources={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
                  pool=[{k:r.get(k) for k in ['image_id','image_path','image_sha256','mask_path','mask_sha256','empty','mask_conflict','reviewed']} for r in rows])
    return rows,small,docs,manifest

def main():
    assert __debug__
    rows,small,docs,manifest=prepare()
    print('Verified 1492 train, 3 empty, 14 reviewed, 64 fine, 22 val',fm.torch.cuda.get_device_name(0),flush=True)
    if '--check' in sys.argv:return
    if (out/'manifest.json').exists():
        assert read(out/'manifest.json')==manifest
    else:
        src=out/'source'
        src.mkdir()
        for name in manifest['sources']:shutil.copy2(Path(__file__).parent/name,src/name)
        shutil.copy2(record,src/record.name)
        dump(out/'manifest.json',manifest)
        dump(out/'environment.json',dict(python=sys.version,torch=fm.torch.__version__,cuda=fm.torch.version.cuda,gpu=fm.torch.cuda.get_device_name(0)))
    fm.OUT=out
    fm.set_seed(0)
    ws=fm.WeakStore()
    manual=fm.LocalStore(docs,out/'manual_targets')
    scores={}
    for arm,pool in zip(arms,[rows,small]):
        scores[arm]=[]
        for seed in seeds:
            root=out/f'seed{seed}'
            root.mkdir(exist_ok=True)
            dest=root/arm
            if not (dest/'final_summary.json').exists():
                assert not dest.exists(),dest
                print('START',arm,seed,flush=True)
                fm.run(arm,pool,docs,manual,ws,len(rows),seed,root)
            info=read(dest/'train_summary.json')
            assert info['pretrain_updates']==935 and info['fine_updates']==1600
            if arm==arms[1]:
                ref=read(root/arms[0]/'train_summary.json')
                assert all(ref[k]==info[k] for k in ['initial_state_sha256','fine_plan_sha256'])
            result=read(dest/'final_summary.json')
            metrics={k:result[k] for k in ['precision4','recall4','short_recall4','near_total_misses','empty_false_paths']}
            metrics['empty_arc_length_px']=result['focused']['empty_arc_length_px']
            scores[arm].append(metrics)
            dump(out/'scores.json',scores)
            print('DONE',arm,seed,metrics,flush=True)
    scores['full_minus_control']=[{k:a[k]-b[k] for k in a} for a,b in zip(*scores.values())]
    verify(rows)
    assert prepare()[3]==manifest
    summary={}
    for name,values in scores.items():
        summary[name]={}
        for k in values[0]:
            xs=[v[k] for v in values]
            summary[name][k]=dict(values=xs,mean=statistics.mean(xs),sd=statistics.stdev(xs))
    dump(out/'summary.json',summary)
    print('COMPLETE verified',flush=True)

if __name__=='__main__':main()

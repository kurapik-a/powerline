"""Create a documented handoff snapshot; never removes original project files."""
from pathlib import Path
import json,hashlib,zipfile,time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'_handoff_packages'
KEEP_MODELS={f'experiments/fullmask_20261109/{a}/fine_phase2.pt' for a in ['full_mask','small_mask_control']}|{f'experiments/b0_freeze_20261109/{a}/phase2.pt' for a in ['seed0_a','seed1','seed2']}
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    OUT.mkdir(exist_ok=True);dest=OUT/'paper_work_同事交接_20261213.zip'
    if dest.exists():raise RuntimeError('Existing archive preserved: '+str(dest))
    candidates=[p for p in ROOT.glob('*.md')]
    for folder in ['transmission_line_dataset_v1_20261024','PowerLine-Curve-Detection','experiments','tools','work']:
        candidates.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    included=[];omitted=[]
    for p in sorted(set(candidates)):
        rel=p.relative_to(ROOT).as_posix();reason=None
        if '__pycache__' in p.parts or p.suffix=='.pyc':reason='Python bytecode cache'
        elif rel.startswith('experiments/') and p.suffix in ['.npy','.npz']:reason='Rebuildable derived target cache'
        elif rel.startswith('experiments/') and p.suffix=='.pt' and rel not in KEEP_MODELS:reason='Historical or intermediate model; reports retained'
        elif rel.startswith('work/') and any(k in p.parts for k in ['ui_test_backup','editor_test_fixture']):reason='Historical UI test fixture'
        elif rel.startswith('work/') and p.suffix=='.log':reason='Historical local review server log'
        if reason:omitted.append({'path':rel,'bytes':p.stat().st_size,'reason':reason})
        else:included.append(p)
    manifest=[];start=time.time()
    for i,p in enumerate(included):
        manifest.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)})
        if (i+1)%1000==0:print('HASHED',i+1,flush=True)
    payload=sum(x['bytes'] for x in manifest)
    info={'date':'2026-12-13','project_root_at_source':str(ROOT),'archive_root':'paper_work',
          'included_count':len(manifest),'uncompressed_bytes':payload,'included_files':manifest,'omitted_files':omitted,
          'note':'Read 同事交接与数据索引_20261213.md first. Review14 remains unconfirmed. Browser localStorage and Python environment are not included.'}
    (OUT/'交接包文件清单_20261213.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        z.writestr('paper_work/交接包文件清单_20261213.json',json.dumps(info,ensure_ascii=False,indent=2))
        for i,(p,entry) in enumerate(zip(included,manifest)):
            assert p.stat().st_size==entry['bytes']
            z.write(p,'paper_work/'+entry['path'])
            if (i+1)%1000==0:print('ARCHIVED',i+1,'of',len(included),flush=True)
    print('VERIFYING CRC',flush=True)
    with zipfile.ZipFile(dest) as z:
        bad=z.testzip();assert bad is None,bad
        assert len(z.namelist())==len(manifest)+1
        for path in KEEP_MODELS:assert 'paper_work/'+path in z.namelist()
    result={'archive':str(dest),'archive_bytes':dest.stat().st_size,'sha256':digest(dest),'files_in_archive':len(manifest)+1,
        'included_payload_bytes':payload,'omitted_count':len(omitted),'crc_verified':True,'elapsed_seconds':time.time()-start}
    (OUT/'交接包校验_20261213.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/(dest.name+'.sha256')).write_text(result['sha256']+'  '+dest.name+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()

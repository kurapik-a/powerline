from pathlib import Path
import json,hashlib,shutil,datetime
ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100';OUT=ROOT/'audit/user_review_20261024';stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');backup=OUT/('before_prefill_'+stamp);backup.mkdir();hashes=json.loads((OUT/'prefill_expected_hashes.json').read_text(encoding='utf-8'));ss=json.loads((REV/'selection.json').read_text(encoding='utf-8'));before={}
for s in ss:
    for folder in ['annotations','centerlines','bezier','labelme']:
        p=REV/folder/(s['id']+'.json');dest=backup/folder;dest.mkdir(exist_ok=True);shutil.copy2(p,dest/p.name)
    before[s['id']]=hashlib.sha256((REV/'annotations'/(s['id']+'.json')).read_bytes()).hexdigest()
changed=[];skipped=[]
def write(folder,id,data):
    p=REV/folder/(id+'.json');tmp=p.with_suffix('.prefill.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
for id,expected in hashes.items():
    p=REV/'annotations'/(id+'.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:skipped.append(id);continue
    d=json.loads((REV/'prefill_proposals'/(id+'.json')).read_text(encoding='utf-8'));curves=d['curves']
    assert not d['training_ready'] and d['review_status']=='unreviewed'
    write('annotations',id,d);write('centerlines',id,{k:v for k,v in d.items() if k!='curves'}|{'curves':[{k:v for k,v in c.items() if k!='bezier_segments'} for c in curves]});write('bezier',id,{k:v for k,v in d.items() if k not in ['curves','unresolved']}|{'curves':[{k:v for k,v in c.items() if k!='centerline'} for c in curves]});write('labelme',id,{'version':'5.0.0','flags':{'unreviewed':True,'prefilled':True},'shapes':[{'label':str(c['physical_instance_id']),'points':c['centerline'],'group_id':None,'description':c['candidate_id'],'shape_type':'linestrip','flags':{'needs_review':True}} for c in curves],'imagePath':f'../../VOCdevkit/VOC2007/JPEGImages/{id}.jpg','imageData':None,'imageHeight':d['height'],'imageWidth':d['width']});changed.append(id)
untouched=[s['id'] for s in ss if s['index']<=73]
assert all(hashlib.sha256((REV/'annotations'/(id+'.json')).read_bytes()).hexdigest()==before[id] for id in untouched)
result={'backup_directory':str(backup),'prefilled_images':len(changed),'prefilled_indices':[s['index'] for s in ss if s['id'] in changed],'curves_prefilled':sum(len(json.loads((REV/'annotations'/(id+'.json')).read_text(encoding='utf-8'))['curves']) for id in changed),'skipped_concurrently_changed_files':skipped,'images_1_to_73_byte_identical':True,'all_prefilled_images_remain_unreviewed':True}
(OUT/'prefill_applied.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=True,indent=2))

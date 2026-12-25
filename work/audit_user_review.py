from pathlib import Path
import json,collections,csv,numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100';OUT=ROOT/'audit'/'user_review_20261024';OUT.mkdir(exist_ok=True)
selection=json.loads((REV/'selection.json').read_text(encoding='utf-8'));rows=[];details=[]
for s in selection:
    d=json.loads((REV/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));initial=json.loads((REV/'initial_annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));old={c['candidate_id']:c for c in initial['curves']};cur={c['candidate_id']:c for c in d['curves']}
    changed=[k for k,c in cur.items() if k in old and c['centerline']!=old[k]['centerline']];new=[k for k in cur if k not in old];deleted=[k for k in old if k not in cur]
    inst=[str(c['physical_instance_id']) for c in d['curves'] if c.get('physical_instance_id') not in [None,'']];missing=sum(c.get('physical_instance_id') in [None,''] for c in d['curves']);counts=collections.Counter(inst)
    invalid=[]
    for c in d['curves']:
        a=np.asarray(c['centerline'],float)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all() or (a<0).any() or (a[:,0]>d['width']-1).any() or (a[:,1]>d['height']-1).any():invalid.append(c['candidate_id'])
    touched=bool(d.get('last_saved_at')) or any(c.get('physical_instance_id') not in [None,''] for c in d['curves']) or bool(changed or new or deleted)
    row={'index':s['index'],'id':s['id'],'saved':bool(d.get('last_saved_at')),'last_saved_at':d.get('last_saved_at',''),'review_status':d.get('review_status'),'training_ready':d.get('training_ready'),'complete':d.get('complete_instance_annotation'),'curves':len(cur),'initial_curves':len(old),'changed_geometry':len(changed),'new_curves':len(new),'deleted_curves':len(deleted),'missing_instance_ids':missing,'unique_instances':len(counts),'reused_instance_ids':';'.join(k for k,v in counts.items() if v>1),'needs_review_curves':sum(c.get('status')=='needs_review' for c in d['curves']),'invalid_curves':';'.join(invalid),'notes':d.get('notes',''),'touched':touched}
    rows.append(row);details.append({'index':s['index'],'id':s['id'],'instance_ids_in_candidate_order':[(c['candidate_id'],c.get('physical_instance_id'),c['status'],len(c['centerline'])) for c in d['curves']],'changed':changed,'new':new,'deleted':deleted})
with (OUT/'per_image_review_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
summary={'saved_count':sum(r['saved'] for r in rows),'reviewed_count':sum(r['review_status']=='reviewed' for r in rows),'training_ready_count':sum(bool(r['training_ready']) for r in rows),'touched_indices':[r['index'] for r in rows if r['touched']],'geometry_changed_images':[r['index'] for r in rows if r['changed_geometry'] or r['new_curves'] or r['deleted_curves']],'invalid_geometry_images':[r['index'] for r in rows if r['invalid_curves']],'missing_ids_in_reviewed':[r['index'] for r in rows if r['review_status']=='reviewed' and r['missing_instance_ids']],'repeated_id_images':[r['index'] for r in rows if r['reused_instance_ids']],'notes':[(r['index'],r['notes']) for r in rows if r['notes']]}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'details.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=True,indent=2));print('LAST SAVED',[(r['index'],r['curves'],r['review_status']) for r in rows if r['saved']][-15:]);print('EXAMPLE ID PATTERNS',details[:3]+details[66:76])

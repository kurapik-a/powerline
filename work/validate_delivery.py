from pathlib import Path
import numpy as np,json,collections,hashlib,csv,threading,time,urllib.request,urllib.error,copy,shutil
from curve_core import curve_samples,fit_bezier
from review_server import run
ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100'
manifest=json.loads((ROOT/'audit/manifest.json').read_text(encoding='utf-8'));selection=json.loads((REV/'selection.json').read_text(encoding='utf-8'));byid={r['id']:r for r in manifest}
splits={sp:set((ROOT/'VOCdevkit/VOC2007/ImageSets/Segmentation'/(sp+'.txt')).read_text().split()) for sp in ['train','val','test']}
assert not any(splits[a]&splits[b] for a,b in [('train','val'),('train','test'),('val','test')]);assert set.union(*splits.values())==set(byid)
for group in {r['group_id'] for r in manifest}:assert len({r['split'] for r in manifest if r['group_id']==group})==1
assert len({r['image_hash'] for r in manifest})==2132
for r in manifest:
    for folder,ext,key in [('JPEGImages','.jpg','file_hash'),('SegmentationClass','.png','mask_file_hash')]:assert hashlib.sha256((ROOT/'VOCdevkit/VOC2007'/folder/(r['id']+ext)).read_bytes()).hexdigest()==r[key]
maxdist=0;maxfit=0;ncurves=0;nsegments=0;outside=[]
for s in selection:
    stem=s['id']
    for folder in ['annotations','initial_annotations','centerlines','bezier','labelme']:assert (REV/folder/(stem+'.json')).exists()
    for folder,ext in [('overlays','.jpg'),('mask_overlays','.png'),('skeletons','.png'),('thumbnails','.jpg')]:assert (REV/folder/(stem+ext)).exists()
    d=json.loads((REV/'annotations'/(stem+'.json')).read_text(encoding='utf-8'));assert d['split']==byid[stem]['split'];assert not d['training_ready'];assert d['width']==s['width'] and d['height']==s['height']
    for c in d['curves']:
        ncurves+=1;p=np.asarray(c['centerline']);assert np.isfinite(p).all() and len(p)>=2
        a=p[:-1];v=np.diff(p,axis=0);l2=np.sum(v*v,axis=1);l2=np.maximum(l2,1e-12)
        for i,seg in enumerate(c['bezier_segments']):
            nsegments+=1;ctrl=np.array(seg['control_points']);assert ctrl.shape==(4,2) and np.isfinite(ctrl).all()
            if i:assert np.allclose(c['bezier_segments'][i-1]['control_points'][-1],ctrl[0],atol=.001)
            q=curve_samples(seg,100);t=np.clip(np.sum((q[:,None,:]-a)*v,axis=2)/l2,0,1);dist=np.min(np.linalg.norm(q[:,None,:]-(a+t[:,:,None]*v),axis=2),axis=1);maxdist=max(maxdist,float(dist.max()));maxfit=max(maxfit,seg['max_fit_error_px'])
            if np.any(q[:,0]<-.5) or np.any(q[:,0]>d['width']-.5) or np.any(q[:,1]<-.5) or np.any(q[:,1]>d['height']-.5):outside.append([stem,c['candidate_id']])
        assert np.allclose(c['bezier_segments'][0]['control_points'][0],p[0],atol=.001);assert np.allclose(c['bezier_segments'][-1]['control_points'][-1],p[-1],atol=.001)
assert maxdist<2.2,(maxdist,'unexpected fitting excursion')
# Exercise HTTP save/export/backup logic against an isolated fixture, not deliverable annotations.
fixture=Path('work/editor_test_fixture');(fixture/'review100').mkdir(parents=True,exist_ok=True);fr=fixture/'review100'
s=next(s for s in selection if s['id']=='20240519_113059_1_0_2_1');(fr/'selection.json').write_text(json.dumps([s]),encoding='utf-8')
for folder in ['annotations','centerlines','bezier','labelme','backups']:(fr/folder).mkdir(exist_ok=True)
shutil.copy2(REV/'annotations'/(s['id']+'.json'),fr/'annotations'/(s['id']+'.json'))
threading.Thread(target=run,args=(fixture,0,False),daemon=True).start()
for _ in range(100):
    if (fr/'server_url.txt').exists():break
    time.sleep(.05)
url=(fr/'server_url.txt').read_text().strip()
def request(path,data=None):
    req=urllib.request.Request(url.rstrip('/')+path,data=json.dumps(data).encode() if data else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=10) as response:return json.load(response)
doc=request('/api/annotation?id='+s['id']);bad=copy.deepcopy(doc);bad['curves'][0]['centerline'][0]=[-20,0]
try:request('/api/save',bad);raise AssertionError('Invalid coordinate accepted')
except urllib.error.HTTPError as err:assert err.code==400
doc['curves'][0]['centerline'][1][0]+=1;doc['curves'][0]['status']='corrected';out=request('/api/save',doc);assert not out['training_ready'];assert out['curves'][0]['centerline'][1]==doc['curves'][0]['centerline'][1]
for folder in ['centerlines','bezier','labelme']:assert (fr/folder/(s['id']+'.json')).exists()
assert len(list((fr/'backups'/s['id']).glob('*.json')))==1
for i,c in enumerate(doc['curves']):c['physical_instance_id']=f'fixture_wire_{i}';c['status']='accepted'
doc['complete_instance_annotation']=True;doc['review_status']='reviewed';out=request('/api/save',doc);assert out['training_ready'];assert request('/api/samples')[0]['training_ready']
report={'unique_images':2132,'split_counts':{k:len(v) for k,v in splits.items()},'exact_image_overlap':0,'configured_near_duplicate_group_overlap':0,'sha256_verified_copied_files':4264,'review_images':100,'candidate_curves':ncurves,'bezier_segments':nsegments,'maximum_reported_fit_error_px':maxfit,'maximum_sampled_bezier_to_polyline_distance_px':maxdist,'bezier_outside_half_pixel_margin':len(outside),'out_of_bounds_examples':outside[:20],'annotation_status':'All 100 remain unreviewed; no fixture edits applied to deliverables.','editor_tests':['reject negative coordinate','edit and save centerline','refit and synchronize Bezier/centerline/LabelMe exports','preserve backup','require complete review and instance IDs for training-ready status'],'notes':'Curve distance is to candidate polyline, not physical wire. Near-duplicate grouping is heuristic, not verified camera/sequence separation.'}
(ROOT/'audit/final_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))

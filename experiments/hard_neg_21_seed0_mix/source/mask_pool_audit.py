"""Train-only mask audit; automatic suspicion is not semantic ground truth."""
import json,csv,hashlib
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,convolve
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from local_data import sample_line
from data import ROOT,LABELS,sha256
from local_run import dump
from train import protected_hashes
OUT=ROOT/'experiments/fullmask_20261109'
DATA=ROOT/'transmission_line_dataset_v1_20261024'
VOC=DATA/'VOCdevkit/VOC2007'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def train_ids():return sorted((VOC/'ImageSets/Segmentation/train.txt').read_text(encoding='utf-8-sig').split())
def sheet(rows,name):
    for page in range(0,len(rows),12):
        rr=rows[page:page+12];canvas=Image.new('RGB',(1440,280*((len(rr)+3)//4)),'white');draw=ImageDraw.Draw(canvas)
        for k,row in enumerate(rr):
            rgb=np.array(Image.open(row['image_path']).convert('RGB'));mask=np.array(Image.open(row['mask_path']))==1
            overlay=rgb.copy();overlay[mask]=(0.4*overlay[mask]+.6*np.array([0,255,255])).astype(np.uint8)
            thumb=Image.fromarray(np.concatenate([rgb,overlay],axis=1));thumb.thumbnail((356,245))
            x=k%4*360;y=k//4*280;canvas.paste(thumb,(x,y+25));draw.text((x+3,y+3),row['image_id'][:40],fill='black')
            draw.text((x+3,y+255),f"fg={row.get('foreground_fraction',0):.3f} cc={row.get('components',0)} empty={row.get('empty',False)}",fill='black')
        dest=OUT/'audit_sheets';dest.mkdir(exist_ok=True);canvas.save(dest/f'{name}_{page//12:03d}.jpg',quality=90)
def main():
    OUT.mkdir(exist_ok=True);ids=train_ids();assert len(ids)==len(set(ids))==1492
    splits={s:set((VOC/f'ImageSets/Segmentation/{s}.txt').read_text(encoding='utf-8-sig').split()) for s in ['train','val','test']}
    assert all(not splits[a]&splits[b] for a,b in [('train','val'),('train','test'),('val','test')])
    groups=list(csv.DictReader((DATA/'audit/split_manifest.csv').open(encoding='utf-8-sig')));metadata={r['id']:r for r in groups}
    memberships={}
    for r in groups:memberships.setdefault(r['group_id'],set()).add(r['split'])
    assert all(len(v)==1 for v in memberships.values())
    goldids=(LABELS.parent/'train.txt').read_text(encoding='utf-8-sig').split();assert set(goldids)<=set(ids)
    gold={i:read(LABELS/f'{i}.json') for i in goldids};before=protected_hashes();dump(OUT/'protected_before.json',before)
    rows=[];cross=[];digests={}
    for index,i in enumerate(ids):
        ip=VOC/'JPEGImages'/f'{i}.jpg';mp=VOC/'SegmentationClass'/f'{i}.png'
        row={'image_id':i,'image_path':str(ip),'mask_path':str(mp),'split':'train','flags':[],'mask_conflict':metadata[i]['mask_conflict'].lower()=='true'}
        try:
            rgb=np.array(Image.open(ip).convert('RGB'));mask=np.array(Image.open(mp));assert mask.ndim==2 and mask.shape==rgb.shape[:2]
            values=np.unique(mask);assert set(values.tolist())<={0,1},values
            fg=mask==1;n=int(fg.sum());cc,lab,stats,_=cv2.connectedComponentsWithStats(fg.astype(np.uint8),8)
            sk=skeletonize(fg);yx=np.argwhere(sk);degree=convolve(sk.astype(np.int16),np.ones((3,3),np.int16))-sk
            row.update(width=rgb.shape[1],height=rgb.shape[0],mask_values=values.tolist(),foreground_pixels=n,foreground_fraction=float(fg.mean()),
                empty=n==0,components=cc-1,tiny_components=int((stats[1:,cv2.CC_STAT_AREA]<10).sum()),skeleton_pixels=int(sk.sum()),
                branch_pixels=int(((degree>2)&sk).sum()),mean_gray=float(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).mean()),
                image_sha256=sha256(ip),mask_sha256=sha256(mp),decode_valid=True)
            pixhash=hashlib.sha256(rgb.tobytes()).hexdigest();digests.setdefault(pixhash,[]).append(i)
            if not n:row['flags'].append('empty_mask_unverified')
            if row['mask_conflict']:row['flags'].append('unresolved_duplicate_mask_conflict')
            if row['foreground_fraction']>.1:row['flags'].append('high_foreground_fraction')
            if row['tiny_components']>50:row['flags'].append('many_tiny_components')
            if i in gold:
                doc=gold[i];gt=[sample_line(f['polyline_xy'],1)[0] for ins in doc['instances'] for f in ins['fragments']];points=np.concatenate(gt) if gt else np.empty((0,2))
                if len(points):
                    dist=distance_transform_edt(~fg) if n else np.full(mask.shape,np.inf)
                    xy=np.rint(points).astype(int);xy[:,0]=xy[:,0].clip(0,mask.shape[1]-1);xy[:,1]=xy[:,1].clip(0,mask.shape[0]-1)
                    hit=int((dist[xy[:,1],xy[:,0]]<=2).sum());d=cKDTree(points).query(yx[:,::-1])[0] if len(yx) else np.empty(0)
                else:hit=0;d=np.full(len(yx),np.inf)
                comparison={'image_id':i,'manual_instances':len(doc['instances']),'manual_points':len(points),'manual_points_near_mask2':hit,
                    'skeleton_points':len(yx),'skeleton_points_near_manual4':int((d<=4).sum())}
                cross.append(comparison);row['manual_crosscheck']=comparison
        except Exception as e:row.update(decode_valid=False,error=str(e));row['flags'].append('invalid_pair')
        rows.append(row)
        if (index+1)%200==0:print('AUDIT',index+1,flush=True)
    valid=[r for r in rows if r['decode_valid']];empty=[r for r in valid if r['empty']]
    sums={k:sum(c[k] for c in cross) for k in ['manual_points','manual_points_near_mask2','skeleton_points','skeleton_points_near_manual4']}
    summary={'train_images':len(rows),'valid_pairs':len(valid),'invalid_pairs':len(rows)-len(valid),'empty_masks':len(empty),
        'mask_conflicts':sum(r['mask_conflict'] for r in rows),'exact_train_duplicate_groups':[v for v in digests.values() if len(v)>1],
        'split_counts':{k:len(v) for k,v in splits.items()},'group_split_disjoint':True,'crosschecked_manual_train':len(cross),
        'crosscheck':sums,'manual_coverage2':sums['manual_points_near_mask2']/max(1,sums['manual_points']),
        'skeleton_near_manual4':sums['skeleton_points_near_manual4']/max(1,sums['skeleton_points']),
        'note':'Only 64 train images have manual centerline comparison. No exact semantic miss/false-label rate exists for other 1428 images. Original mask provenance unknown.'}
    dump(OUT/'audit_rows.json',rows);dump(OUT/'mask_audit_summary.json',summary);dump(OUT/'manual_train_crosscheck.json',cross)
    rng=np.random.default_rng(20261109);sample=[valid[k] for k in rng.choice(len(valid),24,replace=False)]
    suspicious=sorted(valid,key=lambda r:(r['foreground_fraction'],r['tiny_components']),reverse=True)[:12]
    low=sorted([r for r in valid if not r['empty']],key=lambda r:r['foreground_fraction'])[:12]
    worst=sorted([r for r in valid if 'manual_crosscheck' in r and r['manual_crosscheck']['manual_points']],key=lambda r:r['manual_crosscheck']['manual_points_near_mask2']/r['manual_crosscheck']['manual_points'])[:12]
    for name,rr in [('random24',sample),('high12',suspicious),('low12',low),('empty',empty),('manual_low12',worst)]:sheet(rr,name)
    assert before==protected_hashes();print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()

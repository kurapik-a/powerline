from pathlib import Path
import json,collections,hashlib,datetime,csv,shutil,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(r'D:\DeepLearning\paper_work');DATA=ROOT/'transmission_line_dataset_v1_20261024';REV=DATA/'review100';VOC=DATA/'VOCdevkit/VOC2007'
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)));stamp=now.strftime('%Y%m%d_%H%M%S');OUT=DATA/'exports'/('reviewed_curves_v1_candidate_'+stamp)
for sub in ['source_annotations','labels','qa','splits','qa/previews']:(OUT/sub).mkdir(parents=True,exist_ok=True)
ss=json.loads((REV/'selection.json').read_text(encoding='utf-8'));rows=[];flags=[];manifest=[];hashes={}
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def intersection(a,b,c,d):return cross(b-a,c-a)*cross(b-a,d-a)<-1e-6 and cross(d-c,a-c)*cross(d-c,b-c)<-1e-6
def curve_sample(seg):
    t=np.linspace(0,1,120);A=np.array([(1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3]).T;return A@np.asarray(seg['control_points'],float)
for s in ss:
    src=REV/'annotations'/(s['id']+'.json');raw=src.read_bytes();hashes[s['id']]=hashlib.sha256(raw).hexdigest();d=json.loads(raw);shutil.copy2(src,OUT/'source_annotations'/src.name);issues=[];warnings=[];instances=collections.defaultdict(list)
    if d.get('review_status')!='reviewed' or not d.get('training_ready'):issues.append({'type':'not_confirmed'})
    imagepath=VOC/'JPEGImages'/(s['id']+'.jpg');maskpath=VOC/'SegmentationClass'/(s['id']+'.png')
    with Image.open(imagepath) as image:
        if list(image.size)!=[d['width'],d['height']]:issues.append({'type':'image_size_mismatch'})
    with Image.open(maskpath) as mask:
        if list(mask.size)!=[d['width'],d['height']]:issues.append({'type':'mask_size_mismatch'})
    seen=set()
    for c in d['curves']:
        cid=c['candidate_id'];iid=c.get('physical_instance_id');p=np.asarray(c['centerline'],float)
        if cid in seen:issues.append({'type':'duplicate_candidate_id','candidate_id':cid})
        seen.add(cid)
        if iid in [None,'']:issues.append({'type':'missing_instance_id','candidate_id':cid})
        if c.get('status') not in ['accepted','corrected']:issues.append({'type':'curve_not_reviewed','candidate_id':cid})
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():issues.append({'type':'invalid_polyline','candidate_id':cid});continue
        if (p<0).any() or (p[:,0]>d['width']-1).any() or (p[:,1]>d['height']-1).any():issues.append({'type':'out_of_bounds','candidate_id':cid})
        delta=np.diff(p,axis=0);lens=np.linalg.norm(delta,axis=1)
        if lens.sum()<1e-6:issues.append({'type':'zero_length_curve','candidate_id':cid})
        if np.any(lens<1e-8):warnings.append({'type':'consecutive_duplicate_points','candidate_id':cid})
        if len(delta)>1:
            cos=np.sum(delta[:-1]*delta[1:],axis=1)/np.maximum(lens[:-1]*lens[1:],1e-8);sharp=np.flatnonzero((cos<-.5)&(np.minimum(lens[:-1],lens[1:])>3))
            for k in sharp:issues.append({'type':'sharp_backtrack_over_120deg','candidate_id':cid,'instance_id':str(iid),'vertex_index_0based':int(k+1),'point_xy':p[k+1].tolist(),'following_point_xy':p[k+2].tolist()})
        crossings=[(i,j) for i in range(len(p)-1) for j in range(i+2,len(p)-1) if intersection(p[i],p[i+1],p[j],p[j+1])]
        if crossings:issues.append({'type':'self_intersecting_polyline','candidate_id':cid,'segment_pairs':crossings})
        segs=c.get('bezier_segments',[])
        if not segs:issues.append({'type':'missing_bezier','candidate_id':cid})
        for j,seg in enumerate(segs):
            cp=np.asarray(seg.get('control_points'),float)
            if cp.shape!=(4,2) or not np.isfinite(cp).all():issues.append({'type':'invalid_control_points','candidate_id':cid});continue
            if j and not np.allclose(segs[j-1]['control_points'][-1],cp[0],atol=.001):issues.append({'type':'discontinuous_bezier_pieces','candidate_id':cid})
            q=curve_sample(seg)
            if (q[:,0]<-.5).any() or (q[:,0]>d['width']-.5).any() or (q[:,1]<-.5).any() or (q[:,1]>d['height']-.5).any():warnings.append({'type':'bezier_samples_outside_half_pixel_margin','candidate_id':cid,'piece_index':j})
        if segs and (not np.allclose(segs[0]['control_points'][0],p[0],atol=.001) or not np.allclose(segs[-1]['control_points'][-1],p[-1],atol=.001)):issues.append({'type':'bezier_endpoint_mismatch','candidate_id':cid})
        instances[str(iid)].append({'fragment_id':cid,'source_candidate_id':cid,'visibility':'observed_candidate','visibility_provenance':'legacy_visible_candidate_not_separately_occlusion_annotated','polyline_xy':p.tolist(),'bezier_segments':segs,'curve_review_status':c.get('status'),'length_px':float(lens.sum())})
    output_instances=[]
    for iid,frags in instances.items():
        pp=np.vstack([f['polyline_xy'] for f in frags]);_,_,vt=np.linalg.svd(pp-pp.mean(axis=0),full_matrices=False);direction=vt[0]
        if direction[1]<0 or (abs(direction[1])<1e-8 and direction[0]<0):direction=-direction
        frags.sort(key=lambda f:float(np.mean(np.asarray(f['polyline_xy'])@direction)))
        output_instances.append({'instance_id':iid,'group_id':None,'track_id':None,'fragments':frags,'fragment_order_rule':'centroid_projection_on_instance_principal_axis','occluded_geometry_ground_truth_available':False})
    qa='needs_fix' if issues else 'structure_checks_passed_pending_full_visual_acceptance'
    label={'schema_version':'powerline_curves_candidate_1.0','image_id':d['image_id'],'width':d['width'],'height':d['height'],'image_path':str(imagepath),'mask_path':str(maskpath),'split':s['split'],'coordinate_system':'original_image_pixel_xy','annotation_status':'human_reviewed','qa_status':qa,'all_target_instances_confirmed_by_annotator':bool(d.get('complete_instance_annotation')),'instances':output_instances,'unknown_or_ignored_regions':[],'occlusion_annotation_status':'not_separately_annotated','mask_provenance':'unknown_until_confirmed','source_annotation_sha256':hashes[s['id']],'source_annotation_path':f'../source_annotations/{src.name}','notes':d.get('notes','')}
    dump(OUT/'labels'/src.name,label)
    row={'sample_index':s['index'],'image_id':s['id'],'split':s['split'],'instances':len(instances),'fragments':len(d['curves']),'bezier_pieces':sum(len(c.get('bezier_segments',[])) for c in d['curves']),'qa_status':qa,'issue_count':len(issues),'warning_count':len(warnings)};rows.append(row)
    manifest.append(row|{'label_file':f'labels/{src.name}','source_sha256':hashes[s['id']]})
    if issues or warnings:flags.append({'sample_index':s['index'],'image_id':s['id'],'issues':issues,'warnings':warnings})
for split in ['train','val','test']:
    for subset in ['all_reviewed','structure_passed']:
        ids=[r['image_id'] for r in rows if r['split']==split and (subset=='all_reviewed' or r['issue_count']==0)]
        (OUT/'splits'/f'{subset}_{split}.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
with (OUT/'qa/per_image_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
dump(OUT/'qa/flags.json',flags);dump(OUT/'manifest.json',manifest)
stats={'captured_at':now.isoformat(),'snapshot_directory':str(OUT),'images':len(rows),'human_confirmed_images':sum(1 for _,d in []),'instances':sum(r['instances'] for r in rows),'visible_fragments':sum(r['fragments'] for r in rows),'bezier_pieces':sum(r['bezier_pieces'] for r in rows),'reviewed_split_counts':dict(collections.Counter(r['split'] for r in rows)),'issue_images':[r['sample_index'] for r in rows if r['issue_count']],'warning_images':[r['sample_index'] for r in rows if r['warning_count']],'structure_passed_images':sum(r['issue_count']==0 for r in rows),'structure_passed_split_counts':dict(collections.Counter(r['split'] for r in rows if r['issue_count']==0)),'source_files_unchanged':all(hashlib.sha256((REV/'annotations'/(id+'.json')).read_bytes()).hexdigest()==h for id,h in hashes.items()),'research_acceptance':'candidate_snapshot_only; known issues excluded from structure_passed lists; physical correctness still requires visual acceptance','ignored_regions_warning':'empty list indicates no explicit regions supplied; it is not proof that no uncertainty exists'}
stats['human_confirmed_images']=sum(json.loads((OUT/'source_annotations'/(s['id']+'.json')).read_text(encoding='utf-8')).get('review_status')=='reviewed' for s in ss)
dump(OUT/'qa/summary.json',stats)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
for item in flags:
    if not item['issues']:continue
    s=next(s for s in ss if s['index']==item['sample_index']);d=json.loads((OUT/'source_annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));im=Image.open(VOC/'JPEGImages'/(s['id']+'.jpg')).convert('RGB');overlay=im.copy();draw=ImageDraw.Draw(overlay)
    cids={f.get('candidate_id') for f in item['issues']}
    for c in d['curves']:
        color='red' if c['candidate_id'] in cids else (0,230,230);pts=[tuple(p) for p in c['centerline']];draw.line(pts,fill=color,width=3 if color=='red' else 1)
        if color=='red':
            for p in pts[-3:]:draw.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill='yellow')
    for issue in item['issues']:
        if 'point_xy'in issue:
            x,y=issue['point_xy'];draw.text((max(0,x-100),max(0,y-30)),issue['candidate_id']+' backtrack',font=font,fill='red',stroke_width=1,stroke_fill='white')
    board=Image.new('RGB',(im.width*2,im.height+35),'white');board.paste(im,(0,35));board.paste(overlay,(im.width,35));ImageDraw.Draw(board).text((5,5),f"#{s['index']} {s['id']} | original / flagged saved geometry",font=font,fill='black');board.save(OUT/'qa/previews'/f"sample_{s['index']:03d}.jpg",quality=93)
report=f'''# 首批人工曲线标签验收与候选导出

快照时间：{stats['captured_at']}。

已核实 100 张均已保存并确认完成，原定训练/验证/测试归属为 64/22/14。按同图实例 ID 聚合后共有 {stats['instances']} 个实例、{stats['visible_fragments']} 个可见片段、{stats['bezier_pieces']} 段已保存 Bézier。

当前发现需要修正的样本：{stats['issue_images']}。结构检查未通过的图不进入 `structure_passed` 清单。该清单只表示通过本次几何/格式检查，不表示已经完成逐根导线的独立视觉验收。

## 已知问题

第 67 张 `snow_114_2_1`，`c002` / 实例 ID 2：末端先到约 `(176.63,510.28)`，又回到 `(173.67,488.80)`，形成约 21 像素的回折。建议对照原图删掉最后这个回折点，或将其移到正确的终点，然后重新保存。主标签没有被自动修改。

其余问题和提示以 `qa/flags.json` 为准。警告不必然是错误，例如相邻边界的 Bézier 采样越界需要结合图像判断。

## 导出内容

- `source_annotations/`：本次逐文件复制的原始复核标签及哈希。
- `labels/`：按 `instance_id → fragments` 聚合的统一候选格式，不连接不可见间隙。
- `splits/all_reviewed_*.txt`：100 张原始划分。
- `splits/structure_passed_*.txt`：排除发现明确结构问题的样本，供开发试验使用。
- `qa/`：逐图表、问题清单、问题图及汇总。

没有补造 group_id、track_id、不可见区域真值或独立可见性标注。默认 visible_candidate 的来源被保留说明，空的忽略区域列表不代表不存在未标不确定区域。

## 下一步

1. 修正并保存本次发现的少量问题，重新验收并冻结正式 gold v1。
2. 在训练/验证子集上开展 M2：固定 8/16/32/64 点、固定 1/2/4/8 段 Bézier 和自适应分段的误差—参数量对比。
3. 由 M2 确定容差和 K_max，再进入固定表示 Transformer 基线。测试 14 张暂不参与选参。

不需要现在重新标注全部 2,132 张。后续根据转换与基线的错误类型，再分批扩充训练集。
'''
(OUT/'README_验收结果.md').write_text(report,encoding='utf-8')
print(json.dumps(stats,ensure_ascii=True,indent=2));(ROOT/'work/latest_acceptance_path.txt').write_text(str(OUT),encoding='utf-8')

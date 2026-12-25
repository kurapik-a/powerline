from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,csv,collections,shutil,time
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from curve_core import fit_bezier,simplify,curve_samples

ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');VOC=ROOT/'VOCdevkit'/'VOC2007';REV=ROOT/'review100'
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def graph_paths(sk):
    yy,xx=np.where(sk);points=set(zip(yy.tolist(),xx.tolist()));adj={}
    for y,x in points:
        ns=[]
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            q=y+dy,x+dx
            if q not in points:continue
            if dy and dx and ((y+dy,x) in points or (y,x+dx) in points):continue
            ns.append(q)
        adj[y,x]=sorted(ns)
    pairs={};branch=[p for p in sorted(points) if len(adj[p])>=3]
    def direction(p,q):
        prev=p;cur=q
        for _ in range(9):
            nxt=[n for n in adj[cur] if n!=prev]
            if len(nxt)!=1:break
            prev,cur=cur,nxt[0]
        v=np.asarray(cur,dtype=float)-p;return v/max(np.linalg.norm(v),1e-6)
    for p in sorted(points):
        ns=adj[p]
        if len(ns)==2:pairs[p,ns[0]]=ns[1];pairs[p,ns[1]]=ns[0]
        elif len(ns)>=3:
            dirs=[direction(p,q) for q in ns];opts=sorted((float(dirs[i]@dirs[j]),i,j) for i in range(len(ns)) for j in range(i))
            used=set()
            for cos,i,j in opts:
                if cos>-.70710678 or i in used or j in used:continue
                pairs[p,ns[i]]=ns[j];pairs[p,ns[j]]=ns[i];used|={i,j}
    visited=set();paths=[]
    def edge(a,b):return (a,b) if a<b else (b,a)
    def walk(a,b):
        path=[a,b];visited.add(edge(a,b));prev,cur=a,b
        while (cur,prev) in pairs:
            nxt=pairs[cur,prev];e=edge(cur,nxt)
            if e in visited:break
            visited.add(e);path.append(nxt);prev,cur=cur,nxt
        return path
    for p in sorted(points):
        for q in adj[p]:
            if (p,q) not in pairs and edge(p,q) not in visited:paths.append(walk(p,q))
    for p in sorted(points):
        for q in adj[p]:
            if edge(p,q) not in visited:paths.append(walk(p,q))
    return paths,branch

if __name__=='__main__':
    if (REV/'annotations').exists() and any((REV/'annotations').glob('*.json')):
        raise SystemExit('Existing review labels found. Refusing to overwrite manual corrections. Use the review editor to continue.')
    samples=json.loads((REV/'selection.json').read_text(encoding='utf-8'))
    for folder in ['annotations','initial_annotations','centerlines','bezier','labelme','overlays','mask_overlays','skeletons','thumbnails','contact_sheets','backups']:(REV/folder).mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17);colors=[(0,255,255),(255,200,0),(255,80,240),(40,255,90),(255,110,80),(130,160,255),(255,255,255)]
    summary=[];start=time.time()
    for s in samples:
        stem=s['id'];im=Image.open(VOC/'JPEGImages'/(stem+'.jpg')).convert('RGB');m=np.asarray(Image.open(VOC/'SegmentationClass'/(stem+'.png')))==1;h,w=m.shape
        lab,n=ndi.label(m,np.ones((3,3)));areas=np.bincount(lab.ravel());minarea=max(3,round(20*w*h/(864*648)));keep=areas>=minarea;keep[0]=False;sk=skeletonize(keep[lab]);paths,branches=graph_paths(sk);branchset=set(branches)
        curves=[];short=[];minlen=max(10,min(h,w)*.025)
        for path in paths:
            xy=np.array([(x,y) for y,x in path],dtype=float);length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
            if length<minlen:short.append(xy.astype(int).tolist());continue
            if tuple(xy[0][::-1])>tuple(xy[-1][::-1]):xy=xy[::-1]
            epsilon=max(.35,min(1.0,min(w,h)/400));p=simplify(xy,epsilon);segs=fit_bezier(p,2);amb=any(point in branchset for point in path)
            curves.append({'candidate_id':f'c{len(curves)+1:03d}','physical_instance_id':None,'status':'needs_review','visibility':'visible_candidate','source_component_id':int(lab[path[0]]),'topology_ambiguous':amb,'centerline':p.tolist(),'bezier_segments':segs,'length_px':round(length,2),'source':'mask_skeleton_local_tangent_pairing' if amb else 'mask_simple_skeleton'})
        flags=[]
        if s['mask_conflict']:flags.append('conflicting_semantic_annotations')
        if branches:flags.append('branching_or_merged_lines')
        if s['interior_endpoints']:flags.append('internal_endpoints_check_occlusion_or_gaps')
        if not m.any():flags.append('empty_mask_requires_negative_or_missing_label_review')
        if min(w,h)<=240:flags.append('low_resolution')
        doc={'schema_version':'1.0','image_id':stem,'image_path':f'../../VOCdevkit/VOC2007/JPEGImages/{stem}.jpg','width':w,'height':h,'coordinate_system':'original_image_pixel_xy','split':s['split'],'review_status':'unreviewed','complete_instance_annotation':False,'training_ready':False,'fit_tolerance_px':2.0,'centerline_simplify_epsilon_px':max(.35,min(1.0,min(w,h)/400)),'instance_policy':'one physical subconductor per instance; no identity inferred across a gap without review','flags':flags,'curves':curves,'unresolved':{'branch_points_xy':[[x,y] for y,x in branches],'short_skeleton_fragments':short,'discarded_mask_component_area_threshold':minarea,'candidate_min_length_px':minlen,'raw_skeleton_path':f'../skeletons/{stem}.png'},'notes':''}
        for folder in ['annotations','initial_annotations']:dump(REV/folder/(stem+'.json'),doc)
        dump(REV/'centerlines'/(stem+'.json'),{k:v for k,v in doc.items() if k!='curves'}|{'curves':[{k:v for k,v in c.items() if k!='bezier_segments'} for c in curves]})
        dump(REV/'bezier'/(stem+'.json'),{k:v for k,v in doc.items() if k not in ['curves','unresolved']}|{'curves':[{k:v for k,v in c.items() if k!='centerline'} for c in curves]})
        labelme={'version':'5.0.0','flags':{'unreviewed':True},'shapes':[{'label':c['candidate_id'],'points':c['centerline'],'group_id':None,'description':'Candidate centerline, physical identity unresolved','shape_type':'linestrip','flags':{'needs_review':True}} for c in curves],'imagePath':f'../../VOCdevkit/VOC2007/JPEGImages/{stem}.jpg','imageData':None,'imageHeight':h,'imageWidth':w}
        dump(REV/'labelme'/(stem+'.json'),labelme)
        Image.fromarray((sk*255).astype('uint8')).save(REV/'skeletons'/(stem+'.png'))
        rgba=np.zeros((h,w,4),dtype='uint8');rgba[m]=[255,30,30,110];Image.fromarray(rgba).save(REV/'mask_overlays'/(stem+'.png'))
        canvas=Image.new('RGB',(w*3,h+42),'white');canvas.paste(im,(0,42));a=np.asarray(im).copy();a[m]=(a[m]*.5+np.array([255,30,30])*.5).astype('uint8');canvas.paste(Image.fromarray(a),(w,42));canvas.paste(im,(2*w,42));d=ImageDraw.Draw(canvas);d.text((6,8),stem+' | original / mask / Bezier candidates',font=font,fill='black')
        for i,c in enumerate(curves):
            for seg in c['bezier_segments']:
                pp=curve_samples(seg);d.line([(float(x+2*w),float(y+42)) for x,y in pp],fill=colors[i%len(colors)],width=2)
            x,y=c['centerline'][0];d.text((x+2*w,y+42),c['candidate_id'],font=font,fill=colors[i%len(colors)])
        canvas.save(REV/'overlays'/(stem+'.jpg'),quality=91)
        thumb=im.copy();thumb.thumbnail((240,180));thumb.save(REV/'thumbnails'/(stem+'.jpg'),quality=85)
        summary.append({'id':stem,'split':s['split'],'curves':len(curves),'bezier_segments':sum(len(c['bezier_segments']) for c in curves),'ambiguous_curves':sum(c['topology_ambiguous'] for c in curves),'short_fragments':len(short),'flags':';'.join(flags)})
        if len(summary)%20==0:print('generated',len(summary),'elapsed',round(time.time()-start),flush=True)
    with (REV/'candidate_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.DictWriter(f,list(summary[0]));cw.writeheader();cw.writerows(summary)
    for page in range(5):
        sheet=Image.new('RGB',(1200,4*220),(245,245,245));d=ImageDraw.Draw(sheet)
        for j,s in enumerate(samples[page*20:page*20+20]):
            x=(j%5)*240;y=(j//5)*220;im=Image.open(REV/'thumbnails'/(s['id']+'.jpg'));sheet.paste(im,(x,y+37));d.text((x+4,y+2),f"#{s['index']:03d} {s['split']}  cluster {s['appearance_cluster']}",font=font,fill='black');d.text((x+4,y+20),s['id'][:24],font=font,fill='black')
        sheet.save(REV/'contact_sheets'/f'page_{page+1:02d}.jpg',quality=90)
    dump(REV/'generation_summary.json',{'sample_count':100,'candidate_curves':sum(x['curves'] for x in summary),'bezier_segments':sum(x['bezier_segments'] for x in summary),'ambiguous_curves':sum(x['ambiguous_curves'] for x in summary),'empty_candidate_images':sum(x['curves']==0 for x in summary),'unreviewed_images':100,'training_ready_images':0})
    print((REV/'generation_summary.json').read_text(),flush=True)

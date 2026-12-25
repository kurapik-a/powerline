from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,collections
from scipy import ndimage as ndi

ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100';OUT=ROOT/'audit/user_review_20261024';VOC=ROOT/'VOCdevkit/VOC2007';ss=json.loads((REV/'selection.json').read_text(encoding='utf-8'));font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
colors=[(0,255,255),(255,180,0),(255,70,230),(40,255,70),(255,90,60),(100,140,255),(255,255,60),(180,80,255),(30,200,130),(255,160,200)]
def color(inst,i):
    try:return colors[(int(inst)-1)%len(colors)]
    except:return colors[i%len(colors)]
def dense(p):
    p=np.array(p,float);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t=np.linspace(0,arc[-1],max(2,int(arc[-1])+1));return np.column_stack([np.interp(t,arc,p[:,k]) for k in range(2)])
def preview(index):
    s=ss[index-1];d=json.loads((REV/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));im=Image.open(VOC/'JPEGImages'/(s['id']+'.jpg')).convert('RGB');w,h=im.size
    current=im.copy();cd=ImageDraw.Draw(current);mask=np.asarray(Image.open(VOC/'SegmentationClass'/(s['id']+'.png')))==1;rgb=np.asarray(im).copy();rgb[mask]=(rgb[mask]*.5+np.array([255,30,30])*.5).astype('uint8')
    for i,c in enumerate(d['curves']):
        pts=[tuple(x) for x in c['centerline']];co=color(c.get('physical_instance_id'),i);cd.line(pts,fill=co,width=2)
        p=pts[len(pts)//2];label=str(c.get('physical_instance_id') or c['candidate_id']);cd.text((p[0]+3,p[1]),label,font=font,fill=co,stroke_width=1,stroke_fill='black')
    canvas=Image.new('RGB',(1440,405),'white');draw=ImageDraw.Draw(canvas);draw.text((4,5),f"#{index} {s['id']} | original / saved instance centerlines / semantic mask",font=font,fill='black')
    for j,part in enumerate([im,current,Image.fromarray(rgb)]):part.thumbnail((480,360));canvas.paste(part,(480*j,40))
    canvas.save(OUT/f'review_{index:03d}.jpg',quality=94)
    return canvas
ixs=[1,3,14,18,22,34,42,49,50,61,66,67,68,69,70,71,72,73]
for page in range(6):
    sheet=Image.new('RGB',(1440,405*3),'white')
    for j,i in enumerate(ixs[page*3:page*3+3]):sheet.paste(preview(i),(0,j*405))
    sheet.save(OUT/f'visual_review_page_{page+1}.jpg',quality=94)
metrics=[]
for s in ss:
    d=json.loads((REV/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'))
    if d['review_status']!='reviewed':continue
    mask=np.asarray(Image.open(VOC/'SegmentationClass'/(s['id']+'.png')))==1;dist=ndi.distance_transform_edt(~mask);curve_data=[]
    for c in d['curves']:
        pts=dense(c['centerline']);q=np.rint(pts).astype(int);dd=dist[q[:,1],q[:,0]]
        curve_data.append({'candidate_id':c['candidate_id'],'instance_id':c['physical_instance_id'],'fraction_more_than_3px_outside_mask':float(np.mean(dd>3)),'max_distance_outside_mask':float(dd.max()),'points':len(c['centerline'])})
    metrics.append({'index':s['index'],'id':s['id'],'curves':curve_data})
(OUT/'mask_alignment_diagnostics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
print('worst_mask_offsets',sorted([(r['index'],c['candidate_id'],round(c['fraction_more_than_3px_outside_mask'],2),round(c['max_distance_outside_mask'],1)) for r in metrics for c in r['curves']],key=lambda x:-x[3])[:20])

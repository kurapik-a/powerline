"""Export numbered read-only comparisons; user decisions never write source labels."""
import csv,json,hashlib,shutil,html,base64
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from data import ROOT,sha256
from train import protected_hashes

BASE=ROOT/'experiments/fullmask_20261109'
OUT=BASE/'标签冲突14处复核'
FONT=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
SMALL=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def overlay(rgb,m,color):
    a=rgb.copy();a[m]=(.55*a[m]+.45*np.array(color)).astype(np.uint8);return a
def panel(image,label,w,h):
    tile=Image.new('RGB',(w,h+40),'white');tile.paste(Image.fromarray(image),(0,40));ImageDraw.Draw(tile).text((10,7),label,font=FONT,fill='black');return tile
def crop_boxes(diff):
    dil=cv2.dilate(diff.astype(np.uint8),np.ones((15,15),np.uint8));n,lab,stats,_=cv2.connectedComponentsWithStats(dil,8)
    boxes=[];h,w=diff.shape
    for k in sorted(range(1,n),key=lambda k:stats[k,4],reverse=True):
        x,y,bw,bh,_=stats[k];cx,cy=x+bw/2,y+bh/2;bw=max(140,bw+40);bh=max(140,bh+40)
        x0=max(0,int(cx-bw/2));y0=max(0,int(cy-bh/2));x1=min(w,int(cx+bw/2));y1=min(h,int(cy+bh/2))
        if any(max(0,min(x1,b[2])-max(x0,b[0]))*max(0,min(y1,b[3])-max(y0,b[1]))>.5*(x1-x0)*(y1-y0) for b in boxes):continue
        boxes.append([x0,y0,x1,y1])
        if len(boxes)==2:break
    return boxes
def main():
    OUT.mkdir(exist_ok=True);assets=OUT/'assets';assets.mkdir(exist_ok=True);comp=OUT/'逐张对比图';comp.mkdir(exist_ok=True);zoom=OUT/'差异局部';zoom.mkdir(exist_ok=True)
    before=protected_hashes();rows=list(csv.DictReader((BASE/'priority_conflict_review14.csv').open(encoding='utf-8-sig')))
    audit={r['image_id']:r for r in json.loads((BASE/'audit_rows.json').read_text(encoding='utf-8'))};assert len(rows)==14
    train=set((ROOT/'transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/ImageSets/Segmentation/train.txt').read_text().split())
    records=[];originals={}
    for number,row in enumerate(rows,1):
        image_id=row['image_id'];assert image_id in train;src=audit[image_id]
        paths=[Path(src['image_path']),Path(src['mask_path']),ROOT/row['alternative']]
        for p in paths:originals[str(p)]=sha256(p)
        rgb=np.array(Image.open(paths[0]).convert('RGB'));a=np.array(Image.open(paths[1]))==1;b=np.array(Image.open(paths[2]))==1;h,w=a.shape
        assert a.shape==b.shape==rgb.shape[:2]
        ao=overlay(rgb,a,[0,255,255]);bo=overlay(rgb,b,[255,64,200]);difference=np.zeros_like(rgb)
        difference[a&b]=[160,160,160];difference[a&~b]=[0,255,255];difference[b&~a]=[255,64,200]
        name=f'{number:02d}_{image_id}'
        for p,suffix in zip(paths,['rgb.jpg','A.png','B.png']):shutil.copy2(p,assets/f'{number:02d}_{suffix}')
        Image.fromarray(difference).save(assets/f'{number:02d}_diff.png')
        canvas=Image.new('RGB',(3*w,2*(h+40)+80),'white');draw=ImageDraw.Draw(canvas)
        draw.text((10,7),f'{number:02d}  {image_id}    IoU={float(row["iou"]):.3f}',font=FONT,fill='black')
        draw.text((10,42),'A=当前训练版（青）   B=原始备份版（粉）   差异图：灰=共有，青=A独有，粉=B独有；颜色不代表对错',font=SMALL,fill='black')
        tiles=[(rgb,'原图'),(ao,'A 当前训练版叠加'),(bo,'B 备份版叠加'),(np.repeat((a*255).astype(np.uint8)[...,None],3,2),'A 原始二值Mask'),(np.repeat((b*255).astype(np.uint8)[...,None],3,2),'B 原始二值Mask'),(difference,'逐像素差异（不等于标注错误）')]
        for k,(im,label) in enumerate(tiles):canvas.paste(panel(im,label,w,h),(k%3*w,80+k//3*(h+40)))
        dest=comp/f'{name}.png';canvas.save(dest)
        boxes=crop_boxes(a!=b);zc=Image.new('RGB',(4*420,len(boxes)*460),'white');zd=ImageDraw.Draw(zc)
        for j,box in enumerate(boxes):
            x0,y0,x1,y1=box
            for k,(im,label) in enumerate([(rgb,'原图'),(ao,'A 当前版'),(bo,'B 备份版'),(difference,'差异')]):
                tile=Image.fromarray(im[y0:y1,x0:x1]);tile.thumbnail((410,400));zc.paste(tile,(k*420+5,j*460+50));zd.text((k*420+5,j*460+7),f'{label}  区域{j+1}',font=FONT,fill='black')
            zd.text((5,j*460+430),f'原图坐标 x={x0}..{x1}, y={y0}..{y1}；按差异区域自动选取，请结合整图判断',font=SMALL,fill='black')
        zpath=zoom/f'{name}_局部.png';zc.save(zpath)
        records.append({'number':number,'image_id':image_id,'iou':float(row['iou']),'different_pixels':int(row['differing_pixels']),
            'image':f'assets/{number:02d}_rgb.jpg','A':f'assets/{number:02d}_A.png','B':f'assets/{number:02d}_B.png','diff':f'assets/{number:02d}_diff.png',
            'comparison':f'逐张对比图/{name}.png','zoom':f'差异局部/{name}_局部.png','crop_boxes':boxes,'source_rgb':str(paths[0]),'source_A':str(paths[1]),'source_B':str(paths[2]),'decision':'未确认','note':''})
    write(OUT/'复核清单.json',records)
    template=(OUT/'review_template.html').read_text(encoding='utf-8')
    embedded=[]
    for r in records:
        copy=dict(r)
        for k in ['image','A','B','diff']:
            p=OUT/r[k];mime='image/jpeg' if p.suffix=='.jpg' else 'image/png'
            copy[k]='data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
        embedded.append(copy)
    (OUT/'复核页面.html').write_text(template.replace('__RECORDS__',json.dumps(embedded,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')
    if not (OUT/'确认记录模板.csv').exists():
        with (OUT/'确认记录模板.csv').open('w',newline='',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f,fieldnames=['编号','图像ID','选择','修改说明']);wr.writeheader();wr.writerows({'编号':r['number'],'图像ID':r['image_id'],'选择':'未确认','修改说明':''} for r in records)
    md=['# 14处标签冲突复核','','编号按图像ID排序，便于回复。A是当前训练目录选定版，B是历史备份版；都不是已判定正确的版本。原标签不覆盖，也不启动新训练。',
        '','建议先打开 `复核页面.html`，逐张切换原图/A/B/差异，可调透明度、放大并记录选择。页面记录仅保存在本浏览器，下载确认JSON后才能交付；不会修改训练标签。也可直接回复“01选A、02选B、03两版都需改：……”等。','',
        '可选：A当前版 / B备份版 / 两版都需修改 / 两版均可 / 暂不确定。IoU低只说明版本差异大，不自动证明哪版错。','','|编号|图像ID|IoU|整图对比|差异局部|','|---|---|---:|---|---|']
    for r in records:md.append(f'|{r["number"]:02d}|{r["image_id"]}|{r["iou"]:.3f}|[打开]({r["comparison"]})|[打开]({r["zoom"]})|')
    (OUT/'复核说明与索引.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    # Two overview sheets: one row per image, original/A/B; every image also has full-resolution standalone PNGs.
    for start in [0,7]:
        sheet=Image.new('RGB',(1260,7*320),'white');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(records[start:start+7]):
            rgb=np.array(Image.open(OUT/r['image']).convert('RGB'));a=np.array(Image.open(OUT/r['A']))==1;b=np.array(Image.open(OUT/r['B']))==1
            for k,im in enumerate([rgb,overlay(rgb,a,[0,255,255]),overlay(rgb,b,[255,64,200])]):
                t=Image.fromarray(im);t.thumbnail((410,270));sheet.paste(t,(k*420+5,j*320+38))
            draw.text((6,j*320+5),f'{r["number"]:02d}  {r["image_id"]}     原图 / A当前版 / B备份版',font=FONT,fill='black')
        sheet.save(OUT/f'总览_{start+1:02d}-{start+7:02d}.jpg',quality=94)
    assert before==protected_hashes();assert all(sha256(Path(p))==h for p,h in originals.items())
    write(OUT/'原标签完整性核对.json',{'protected_files':len(before),'protected_unchanged':True,'source_files':originals,'all_originals_unchanged':True,'training_started':False,'decisions_applied':False})
    print('PREPARED 14 comparisons, 14 detail sheets, 2 overview sheets; originals unchanged')
if __name__=='__main__':main()

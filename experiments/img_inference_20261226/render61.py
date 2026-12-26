from pathlib import Path
import json,csv,cv2,numpy as np,shutil
from PIL import Image,ImageDraw,ImageFont
o=Path(__file__).resolve().parent
inv=o.parent/'img_audit_20261226/img_inventory.csv'
rows=[r for r in csv.DictReader(inv.open(encoding='utf-8-sig')) if not r['duplicate_of']]
names=['B0','C0','L4','A']
titles=['B0-Full','C0 · VGG16','L4 · ThinLine-HRNet','L4 + anchored']
palette=['24F4FF','FF627A','9AFF44','FFAE28','CFA2FF','FA67E3','47A4FF','FFE959','39F7A1','FF844C','B2D7FF','FFACE6']
def draw(im,d):
    pic=np.array(im)
    def pt(p):return np.rint((np.asarray(p)+.5)*np.array(im.size)/d['size']-.5).astype('int32')
    for j,g in enumerate(d['groups']):
        color=tuple(bytes.fromhex(palette[j%len(palette)]))
        for p in g:
            pts=pt(p)
            for c,w in [((13,22,34),3),(color,2)]:cv2.polylines(pic,[pts],False,c,w,cv2.LINE_AA)
    for a,b,v in d['links']:
        for e in [a,b]:cv2.circle(pic,tuple(pt(e)),4,(255,240,50) if v else (255,255,255),1,cv2.LINE_AA)
    return Image.fromarray(pic)
def font(s):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',s)
def label(x,y,t,s=20,c='#dbe5ef'):pen.text((x,y),t,font=font(s),fill=c)
stats=[]
for folder in ['grids','data']:(o/folder).mkdir(exist_ok=True)
index=[]
for i,r in enumerate(rows,1):
    key=f'{i:02}'
    path=Path(r['file'])
    title=path.parent.name+' / '+path.stem if i<=40 else path.name.split('__')[1].split('_jpg')[0]
    index.append(key+'   '+title)
    w,h=int(r['width']),int(r['height'])
    tw=704 if i<=40 else 580
    th=round(tw*h/w)
    pic=Image.open(o/f'rgb/{key}.png').resize((tw,th),Image.Resampling.LANCZOS)
    page=Image.new('RGB',((tw+10)*4+22,2*th+228),'#111b29')
    pen=ImageDraw.Draw(page)
    label(16,10,f'{key} / 61     {title}      ·      {w} × {h}',26,'#ffffff')
    label(16,54,'颜色按实例循环，仅限单格内识别。黄圈为可见补线端点，白圈为仅关联身份的端点。  数量是预测实例数，无人工真值。')
    data=[]
    for t,tag in enumerate(['native','864']):
        src={}
        for name in names[:3]:
            rec=json.loads((o/f'pred/{key}_{tag}_{name}.json').read_text())
            size=rec.pop('size')
            src.update(rec)
        for j,name in enumerate(names):
            d=src[name]
            d['size']=size
            lengths=[sum(np.linalg.norm(np.diff(np.array(p),axis=0)*[w/size[0],h/size[1]],axis=1).sum() for p in g) for g in d['groups']]
            n=len(lengths)
            v=sum(int(z) for a,b,z in d['links'])
            stats.append(dict(id=key,file=r['file'],category='field' if i<=40 else 'close',input=tag,width=size[0],height=size[1],model=name,instances=n,arc_px=round(sum(lengths),2),max_arc=round(max(lengths,default=0),2),visible=v,hidden=len(d['links'])-v))
            x,y=16+j*(tw+10),102+t*(th+62)
            text=('原图' if not t else '缩放')+f' {size[0]}×{size[1]}    {titles[j]}    {n} 个'
            if j==3:text+=f"   {len(d['links'])} 连接"
            label(x,y,text,22,'#65ebdf' if j==3 else '#ffffff')
            page.paste(draw(pic,d),(x,y+38))
            data.append(d)
    page.save(o/f'grids/{key}.jpg',quality=94,subsampling=0)
    (o/f'data/{key}.js').write_text('show('+str(i)+','+json.dumps(data,separators=(',',':'))+')')
(o/'list.js').write_text('const list='+json.dumps(index))
with (o/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=stats[0])
    writer.writeheader()
    writer.writerows(stats)


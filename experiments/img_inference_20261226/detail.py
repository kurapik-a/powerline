from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,numpy as np
o=Path(__file__).resolve().parent
i=4
pic=Image.open(o/f'rgb/{i:02}.png')
out=Image.new('RGB',(1250,850),'#101b28')
pen=ImageDraw.Draw(out)
def label(x,y,s,c='white',n=22):
    pen.text((x,y),s,c,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n))
label(20,15,'04   /   左侧导线束局部放大     ·     相同底图与显示比例',n=26)
for k,(name,tag,title) in enumerate([('','','原始像素'),('L4','native','L4 原图'),('A','native','关联后 · 原图'),('A','864','关联后 · 864')]):
    x=20+k*306
    label(x,65,title,'#6aead9')
    crop=pic.crop((752,0,897,340)).resize((290,680),Image.Resampling.BICUBIC)
    draw=ImageDraw.Draw(crop)
    if name:
        r=json.loads((o/f'pred/{i:02}_{tag}_L4.json').read_text())
        def pt(u):return tuple(((np.array(u)+.5)*[1920,1080]/r['size']-[752,0])*2)
        for j,g in enumerate(r[name]['groups']):
            for p in g:
                draw.line(list(map(pt,p)),['#00ffff','#ff3653','#79ff13','#ffc525','#be73ff','#ff54dc'][j%6],width=3)
        for a,b,v in r[name]['links']:
            for q in [a,b]:
                u,t=pt(q)
                draw.ellipse((u-7,t-7,u+7,t+7),outline='yellow' if v else 'white',width=2)
    out.paste(crop,(x,105))
label(20,800,'颜色按预测实例循环。黄圈标出可见补线，白圈仅合并身份。缩放预测已投回原图。','#dae5f5',20)
out.save(o/'detail04.jpg',quality=96,subsampling=0)

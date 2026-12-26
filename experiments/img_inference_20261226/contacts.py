from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,sys
o=Path(__file__).resolve().parent
w=int(sys.argv[1])
ids=list(map(int,sys.argv[2:]))
cols=['rgb','B0','C0','A'] if (o/f'pred/{ids[-1]:02}_native_B0.json').exists() else ['rgb','A']
h=w*3//4 if ids[-1]<=40 else w
im=Image.new('RGB',(len(cols)*w,len(ids)*(h+20)*2),'#182333')
pen=ImageDraw.Draw(im)
for j,i in enumerate(ids):
    pic=Image.open(o/f'rgb/{i:02}.png')
    pic.thumbnail((w,h))
    for m,tag in enumerate(['native','864']):
        y=(j*2+m)*(h+20)
        for k,n in enumerate(cols):
            x=k*w
            im.paste(pic,(x,y+20))
            if not k:
                pen.text((x,y),str(i)+' '+tag)
                continue
            r=json.loads((o/f"pred/{i:02}_{tag}_{'L4' if n=='A' else n}.json").read_text())
            pt=lambda q:(x+q[0]*pic.width/r['size'][0],y+20+q[1]*pic.height/r['size'][1])
            d=r[n]
            pen.text((x,y),f"{n} {len(d['groups'])} / {len(d['links'])}")
            for l,g in enumerate(d['groups']):
                for p in g:pen.line(list(map(pt,p)),['cyan','red','lime','orange','magenta'][l%5],width=2)
            for a,b,v in d['links']:
                for q in [a,b]:
                    u,t=pt(q)
                    pen.ellipse((u-3,t-3,u+3,t+3),outline='yellow' if v else 'white')
im.save(o/f'contact{ids[0]}.jpg',quality=94,subsampling=0)

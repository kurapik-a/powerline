import sys,json,csv
from ttdata import *
from PIL import ImageDraw,ImageFont
sys.path.insert(0,str(C/'vendor'))
from pycocotools import mask as masks
from collections import defaultdict
ds=index()['val']
def load(name):
    data=defaultdict(list)
    for p in json.loads((C/f'tt_val_{name}_pred.json').read_text()):data[p['image_id']].append(p['segmentation'])
    return data
init=load('init');tuned=load('transfer')
scores={int(r['id']):r for r in csv.DictReader((O/'tt_val_transfer.csv').open())}
def mask(data,i):
    if i not in data:return np.zeros((486,864),np.uint8)
    return cv2.resize(masks.decode(masks.merge(data[i])),(864,486),interpolation=cv2.INTER_AREA)
def render(rgb,m,col):
    v=rgb.copy()
    v[cv2.dilate(m,np.ones((3,3),np.uint8))>0]=col
    return Image.fromarray(v)
def recall(r):
    a=scores[r['image_id']]
    return int(a['gr4'])/max(1,int(a['n_gt_skel']))
def pick(k):
    a=[r for r in ds if int(scores[r['image_id']][k])>=500 and int(scores[r['image_id']][k])>int(scores[r['image_id']]['bright' if k=='dark' else 'dark'])]
    return sorted(a,key=recall)[len(a)//2]
sel=[pick('bright'),pick('dark'),min([r for r in ds if int(scores[r['image_id']]['n_gt_skel'])>=500],key=recall)]
im=Image.new('RGB',(1744,3*276+70),'#112034')
pen=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
for j,title in enumerate(['TTPLA 验证图','导线标注','迁移前 · v2','迁移后 · v2']):
    pen.text((12+434*j,10),title,font=font,fill='white')
for k,r in enumerate(sel):
    a=np.load(C/(r['key']+'.npy'))
    rgb=a[:,:,:3];iid=r['image_id']
    for j,pic in enumerate([Image.fromarray(rgb),render(rgb,a[:,:,3],(255,205,42)),render(rgb,mask(init,iid),(32,255,212)),render(rgb,mask(tuned,iid),(32,255,212))]):
        im.paste(pic.resize((426,240),Image.Resampling.LANCZOS),(10+434*j,56+276*k))
    pen.text((10,297+276*k),['亮线为主','暗线为主','低召回样例'][k]+'   '+r['key'],font=font,fill='white')
im.save(O/'tt_comparison.jpg',quality=95,subsampling=0)


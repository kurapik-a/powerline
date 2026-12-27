"""Render stored predictions only; no GPU model calls."""
from mix_train import M,K,P,read,old,C,np,Image
from ttdata import index,cv2
from PIL import ImageDraw,ImageFont
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(C/'vendor'))
from pycocotools import mask as masks
folder=M/'visuals'
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
labels=['人工标注','A   原始 v2','B   航拍微调','C   监控 + 反转','D   混合','E   混合 + 反转']
def panel(pics,file,title,note):
    w,h=pics[0].size
    W,H=672,round(672*h/w)
    out=Image.new('RGB',(3*(W+10)+10,2*(H+50)+90),'#101d2d')
    draw=ImageDraw.Draw(out)
    draw.text((12,8),title,font=font,fill='#eff5fa')
    for j,im in enumerate(pics):
        x,y=10+j%3*(W+10),53+j//3*(H+50)
        draw.text((x,y),labels[j],font=font,fill='#faca55' if not j else '#6ae8e4')
        out.paste(im.resize((W,H),Image.Resampling.LANCZOS),(x,y+35))
    draw.text((10,2*(H+50)+48),note,font=small,fill='#c1d4e5')
    out.save(file,quality=92,subsampling=0)
def linepic(rgb,groups,color,ann=None):
    a=rgb.copy()
    for g in groups:
        for p in g:
            q=np.rint(p).astype(np.int32)
            cv2.polylines(a,[q],False,(15,26,43),3,cv2.LINE_AA)
            cv2.polylines(a,[q],False,color,1,cv2.LINE_AA)
    if ann:
        for u,v,vis,label in ann['links']:
            for t in [u,v]:
                q=np.rint(ann['paths'][t//2][-(t%2)]).astype(int)
                cv2.circle(a,tuple(q),5,dict(cross=(255,57,74),same=(74,255,90),unknown=(255,255,255))[label],2,cv2.LINE_AA)
    return Image.fromarray(a)
def monitor():
    dest=folder/'val22'
    dest.mkdir(exist_ok=True,parents=True)
    for d in old.load_confirmed_docs()[1]:
        i=d['image_id']
        rgb=np.array(Image.open(d['image_path']).convert('RGB'))
        ps=[linepic(rgb,[[f['polyline_xy'] for f in ins['fragments']] for ins in d['instances']],(255,201,40))]
        for arm in 'ABCDE':
            a=read(K/arm/(i+'_display.json'))
            ps.append(linepic(rgb,a['groups'],(30,255,242),a))
        panel(ps,dest/(i+'.jpg'),'固定监控   /   '+i,'黄色为标注，青色为关联后预测。连接端点的绿圈为同线，红圈为串线，白圈为无法归属。')
def aerial():
    dest=folder/'tt_val109'
    dest.mkdir(exist_ok=True,parents=True)
    allpred={}
    for arm in 'ABCDE':
        f=C/('tt_val_'+('init' if arm=='A' else 'transfer')+'_pred.json') if arm in 'AB' else K/('tt_val_'+arm+'_pred.json')
        q=defaultdict(list)
        for row in read(f):q[row['image_id']].append(row['segmentation'])
        allpred[arm]=q
    for r in index()['val']:
        a=np.load(C/(r['key']+'.npy'))
        def pic(mask,col):
            b=a[:,:,:3].copy()
            b[cv2.dilate(mask,np.ones((3,3),np.uint8))>0]=col
            return Image.fromarray(b)
        ps=[pic(a[:,:,3],(255,201,40))]
        for arm in 'ABCDE':
            blobs=allpred[arm][r['image_id']]
            m=cv2.resize(masks.decode(masks.merge(blobs)),(864,486),interpolation=cv2.INTER_AREA) if blobs else np.zeros((486,864),np.uint8)
            ps.append(pic(m,(30,255,242)))
        panel(ps,dest/(r['key']+'.jpg'),'TTPLA  验证集   /   '+r['key'],'黄色为导线标注，青色为中心线生成的实例掩膜。为便于查看，等量加粗显示。')
if __name__=='__main__':
    for arg in sys.argv[1:]:dict(monitor=monitor,aerial=aerial)[arg]()

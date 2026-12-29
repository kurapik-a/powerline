"""Plot real TTPLA validation predictions over the RGB input. Never reads the test split."""
from pathlib import Path
import sys,hashlib,json,math
V=Path(__file__).resolve().parent;E=V.parent
L=E/'ttpla_long_20261228'
sys.path.insert(0,str(L))
import grid as g
from grid import np,cv2,q,read,savecsv,csvload
from PIL import Image,ImageDraw,ImageFont
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def f1(r):
    p=r['ms4']/max(1,r['n_pred_pts']);t=r['gr4']/max(1,r['n_gt_skel'])
    return round(200*p*t/max(p+t,1e-12),2) if r['n_gt_skel'] else None
def plot(rgb,mask,c,wide):
    b=np.ascontiguousarray((rgb*.69).astype('uint8'))
    if wide:mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    b[mask>0]=c
    return b
def line(ps):
    out=np.zeros((486,864),np.uint8)
    for p in ps:cv2.polylines(out,[np.rint(p).astype(np.int32)],False,1,1)
    return out
def font(sz,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',sz)
def board(key,arrays,row,mode):
    if mode=='seg':
        kinds=['rgb','gt','maskmap','seg']
        labels=['输入图像','TTPLA  标注区域','SegFormer-B0  预测区域  ·  阈值 0.25','从预测区域提取的中心线']
        title='SegFormer-B0     /     从语义分割到中心线'
    else:
        kinds=['rgb','gt','seg','d1','mask','yolact']
        labels=['输入图像','TTPLA  标注区域','SegFormer-B0','D1  关联前','Mask R-CNN','YOLACT']
        title='TTPLA     /     四种方法的中心线'
    W=864;H=486;gap=16
    sheet=Image.new('RGB',(1776,88+len(kinds)//2*(H+60)+48),'#101e2b');d=ImageDraw.Draw(sheet)
    d.text((19,19),title,fill='white',font=font(34,True))
    d.text((1756,29),'VAL    /    '+key,anchor='ra',fill='#b8cddc',font=font(25,True))
    for j,(t,label) in enumerate(zip(kinds,labels)):
        x=16+(j%2)*(W+gap);y=88+(j//2)*(H+60)
        d.text((x,y),label,fill=('#4de9cb' if t=='gt' else '#f4f7fa'),font=font(24,True))
        if t in row and t not in ['key','gt']:
            text=f"F1@4   {row[t]:.2f}%" if row[t]!=None else f"空图    {row[t+'_paths']} 条假路径"
            d.text((x+W,y),text,font=font(24,True),anchor='ra',fill='#ffcc70')
        sheet.paste(Image.fromarray(arrays[t]),(x,y+43))
    d.text((16,sheet.height-45),'青绿为标注，橙色为预测区域，黄色为提取的路径。中心线仅为展示加粗。   /   Seed 0     ·     864 × 486',font=font(21),fill='#bdd1df')
    sheet.save(V/'views'/key/(mode+'_panel.jpg'),quality=94,subsampling=0)
def main():
    cfg=read(L/'freeze.json')['arms']
    assert sha(L/'freeze.json')==read(L/'complete.json')['lock']
    keys=[r['key'] for r in read(g.P/'ttmanifest.json')['val']]
    truth=read(g.B/'cache_hashes.json')
    ref={};masks={};hashes={}
    for a in g.ARMS:
        z=cfg[a]['selected'];ep=z['epoch'];sub=g.tag(a,ep)
        ready=read(sub/'ready.json')
        assert ready['weight']==z['weight']==sha(g.path(a,ep)) and ready['keys']==keys
        idx=ready['grid'].index([z['score'],z['pixel']])
        masks[a]=(sub,idx)
        ref[a]={r['key']:r for r in csvload(L/a/f'val_{ep:02}.csv') if float(r['score'])==z['score'] and float(r['pixel'])==z['pixel']}
    summary=[];metric={a:[] for a in [*g.ARMS,'d1']}
    for i,k in enumerate(keys):
        dest=V/'views'/k;dest.mkdir(exist_ok=True,parents=True)
        f=g.C/(k+'.npy');assert sha(f)==truth[k]
        arr=np.load(f);rgb=arr[:,:,:3].copy();gt=arr[:,:,3];sk=arr[:,:,5]
        images={'rgb':rgb,'gt':plot(rgb,gt,(29,255,191),False)}
        row=dict(key=k,gt=int(sk.sum()))
        for a in metric:
            if a=='d1':
                with np.load(V/'raw'/(k+'.npz')) as z:ps=[z[t] for t in z.files]
            else:
                sub,idx=masks[a];p=sub/(k+'.npy')
                hashes[a+'/'+k]=sha(p)
                mask=np.unpackbits(np.load(p)[idx]).reshape(sk.shape)
                ps=q.trace_prob_skeleton(mask,.5,12.)
                if a=='seg':images['maskmap']=plot(rgb,mask,(255,133,42),False)
            r=q._score_one(ps,gt,sk,np.zeros_like(gt),1.)
            if a!='d1':
                assert all(int(ref[a][k][t])==r[t] for t in ['ms4','gr4','n_pred_pts','n_gt_skel','n_paths']),(k,a)
            metric[a].append(r)
            row[a]=f1(r);row[a+'_paths']=r['n_paths']
            images[a]=plot(rgb,line(ps),(255,220,42),True)
        for name,b in images.items():
            Image.fromarray(b).save(dest/(name+'.jpg'),quality=95,subsampling=0)
        for mode in ('seg','compare'):board(k,images,row,mode)
        summary.append(row)
        if i%25==0:print(i,k,flush=True)
    savecsv(V/'summary.csv',summary)
    totals={a:q._agg_run(v,'val',a,0,'864')['skel_f1_4'] for a,v in metric.items()}
    for a in g.ARMS:assert abs(totals[a]-cfg[a]['selected']['f1'])<.00501
    print(totals)
    g.dump(V/'cache_sha.json',hashes)
    g.dump(V/'index.json',summary)
    g.dump(V/'audit.json',dict(source=sha(Path(__file__)),freeze=sha(L/'freeze.json'),split='val',n=len(summary),totals=totals,
             raw=read(V/'raw/meta.json'),raw_code=sha(V/'raw_cpu.py'),metrics=sha(g.B/'metrics.py'),labels=sha(g.B/'cache_hashes.json'),
             manifest=sha(g.P/'ttmanifest.json'),cache=sha(V/'cache_sha.json'),code='0be3e10',seed=0))
if __name__=='__main__':main()


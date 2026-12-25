"""Matched short fragments and three frozen validation predictions, offline only."""
from pathlib import Path
import json,csv,sys,hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[1]
d=root/'experiments'/(sys.argv[1] if len(sys.argv)>1 else 'b0_full_reeval_20261224')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(k):
    with (d/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,records):
    with (d/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(d/k)==v for k,v in read(d/'verified.json')['hashes'].items())
fs=rows('per_fragment')
def key(r):return (r['image'],r['id'],r['fragment_id'])
lookup={(r['version'],int(r['seed']),key(r)):r for r in fs}
assert len(lookup)==len(fs)
sets=[{key(r) for r in fs if r['version']==v and r['short']=='1'} for v in ['old','new']]
both=sets[0]&sets[1]
records=[];details=[]
for v,s in zip(['old','new'],sets):
    for k in sorted(s):
        samples=[lookup[v,j,k] for j in range(3)]
        rec=dict(image=k[0],instance=k[1],fragment=k[2],version=v,common=int(k in both),
                 points=samples[0]['points'],length=samples[0]['length_px'],
                 **{f'seed{j}_hits':a['covered4'] for j,a in enumerate(samples)},
                 near_misses=sum(float(a['recall4'])<.1 for a in samples))
        details.append(rec)
    for name,sub in [('common',both),('only_'+v,s-both),('all',s)]:
        a=[r for r in details if r['version']==v and (r['image'],r['instance'],r['fragment']) in sub]
        n=sum(int(r['points']) for r in a)
        hits=[sum(int(r[f'seed{j}_hits']) for r in a) for j in range(3)]
        records.append(dict(version=v,group=name,fragments=len(sub),samples=n,
                      **{f'seed{j}_coverage':h/n for j,h in enumerate(hits)},mean=np.mean(hits)/n))
write('short_detail.csv',details);write('short_groups.csv',records)
print(records)
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bg='#111e2f'
fig,axes=plt.subplots(3,4,figsize=(13.8,8.6),facecolor=bg)
cases=[('20240520_020214_2_0_2_1',['c015','c016'],[218,400,101],'020214   ·   ID 15 和 16'),
       ('20240519_063014_2_0_2_1',['c006'],[150,581,95],'063014   ·   ID 6'),
       ('1854_20240520_050214_2_0_2_1',['c021'],[534,362,56],'1854   ·   ID 38 短段')]
for row,(i,ids,(x,y,r),label) in enumerate(cases):
    doc=read(d/'new'/(i+'.json'));assert doc['split']=='val'
    im=np.array(Image.open(doc['image_path']).convert('RGB'))
    rr=[(str(a['instance_id']),f['fragment_id'],np.array(f['polyline_xy'])) for a in doc['instances'] for f in a['fragments'] if f['fragment_id'] in ids]
    assert len(rr)==len(ids)
    meta=next(a for a in rows('manifest') if a['image']==i)
    for col,ax in enumerate(axes[row]):
        ax.imshow(im,interpolation='nearest')
        title=label
        if col:
            seed=col-1;pred=root/f'experiments/fullmask_reviewed_v1/seed{seed}/full_mask/val/predictions/{i}.json'
            assert sha(pred)==meta[f'seed{seed}_sha']
            for p in read(pred):
                ax.plot(*np.array(p).T,color='#ff9955',lw=2.4)
            counts=[]
            for lid,fid,p in rr:
                a=lookup['new',seed,(i,lid,fid)]
                counts.append(a['covered4']+'/'+a['points'])
                ax.plot(*p.T,color='#23ffdf',lw=1.6,ls='--')
                ax.scatter(*p[[0,-1]].T,s=24,c='#23ffdf',ec=bg,lw=.8,zorder=5)
            title='Seed '+str(seed)+'    '+'     '.join(counts)
        ax.set_xlim(x-r,x+r);ax.set_ylim(y+r*.7,y-r*.7)
        ax.set_title(title,color='white',fontproperties=font,fontsize=11,pad=6);ax.axis('off')
fig.subplots_adjust(left=.015,bottom=.06,right=.985,top=.945,hspace=.21,wspace=.03)
fig.text(.5,.014,'青色虚线为选定的修订标注，橙色实线为原预测。数字为 4 像素内覆盖点数 / 标注采样点数。首行按 ID 15、16 排列。',ha='center',color='white',fontproperties=font,fontsize=11)
fig.savefig(d/'漏检复查.png',dpi=106)

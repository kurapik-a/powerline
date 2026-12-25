from wire_clean import *
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
folder=out/'clean_train'
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def jpg(i):return voc/'JPEGImages'/(i+'.jpg')
def raw(i):return 'data:image/jpeg;base64,'+base64.b64encode(jpg(i).read_bytes()).decode()
def fine():
    data=[]
    for r in rows(out/'fine86.csv'):
        i=r['image'];old=read(m/'labels_train_val'/(i+'.json'));d=read(root/r['path'])
        seg=lambda doc:[dict(id=a['instance_id'],f=f['fragment_id'],p=f['polyline_xy']) for a in doc['instances'] for f in a['fragments']]
        warnings=[]
        for l in seg(d):
            p=np.array(l['p']);zz,ee,sharp,tiny=issues(p)
            for idx in zz:
                warnings.append([l['id'],l['f'],'折返',*p[idx].tolist()])
            for end in ee:warnings.append([l['id'],l['f'],'短折',*p[-end].tolist()])
            if sharp or tiny:
                u=np.diff(p,axis=0)
                for idx in np.flatnonzero(np.linalg.norm(u,axis=1)<.25):
                    warnings.append([l['id'],l['f'],'极短边',*p[idx].tolist()])
                angles=np.arctan2(u[:-1,0]*u[1:,1]-u[:-1,1]*u[1:,0],(u[:-1]*u[1:]).sum(1))
                for idx in np.flatnonzero(abs(np.degrees(angles))>110)+1:
                    warnings.append([l['id'],l['f'],'急转',*p[idx].tolist()])
        data.append(dict(id=i,original=seg(old),current=seg(d),rgb=raw(i),flags=warnings,split=r['split'],status=r['status'],edit=int(r['edited'])))
    data.sort(key=lambda a:(-sum(x[2]=='折返' for x in a['flags']),-len(a['flags']),a['id']))
    html=(root/'tools/wire_gallery.html').read_text(encoding='utf-8-sig')
    (out/'精标86复查.html').write_text(html.replace('/*DATA*/',json.dumps(data,ensure_ascii=False)),encoding='utf8')
def fine_examples():
    cases=[('554_',6,'折返'),('726_',1,'短折'),('snow_113_',15,'急转'),('snow_104_',10,'极短边')]
    rows86=rows(out/'fine86.csv')
    fig,axes=plt.subplots(len(cases),3,figsize=(12,11),facecolor='#101d2d')
    for j,(prefix,lid,kind) in enumerate(cases):
        r=next(x for x in rows86 if x['image'].startswith(prefix) and int(x['latest_ends'] or 0))
        i=r['image'];im=Image.open(jpg(i))
        latest=read(root/r['path']);old=read(m/'labels_train_val'/(i+'.json'))
        for line in latest['instances']:
            if int(line['instance_id'])!=lid:continue
            for f in line['fragments']:
                p=np.array(f['polyline_xy']);z,e,s,t=issues(p)
                if kind=='折返' and z:center=p[z[len(z)//2]]
                elif kind=='短折' and e:center=p[-e[0]]
                elif kind=='急转' and s:
                    u=np.diff(p,axis=0)
                    center=p[np.argmin((u[:-1]*u[1:]).sum(1)/(np.linalg.norm(u[:-1],axis=1)*np.linalg.norm(u[1:],axis=1)))+1]
                elif kind=='极短边' and t:center=p[np.linalg.norm(np.diff(p,axis=0),axis=1).argmin()]
                else:continue
                break
            else:continue
            break
        else:raise ValueError(i)
        x,y=center;span=37 if j==0 else 24
        x=np.clip(x,span*.72,im.width-span*.72);y=np.clip(y,span*.48,im.height-span*.48)
        for k,ax in enumerate(axes[j]):
            ax.imshow(im,interpolation='nearest')
            if k:
                for line in (old if k==1 else latest)['instances']:
                    for f in line['fragments']:
                        a=np.array(f['polyline_xy'])
                        ax.plot(*a.T,'-o',ms=4,mfc='white',mec='black',mew=.5,lw=1.2,color='#ffce43' if k==1 else '#00f6da')
                ax.add_patch(plt.Circle(center,2.6,color='#ff527c',fill=False,lw=1.3))
            ax.set_xlim(x-span,x+span);ax.set_ylim(y+span*.64,y-span*.64)
            label=[i,'冻结版',('最新修订' if int(r['edited']) else '沿用冻结版')+f'  /  ID {lid}  /  '+kind][k]
            ax.set_title(label,color='white',fontproperties=font,fontsize=10)
            ax.axis('off')
    plt.subplots_adjust(.01,.01,.99,.97,.02,.20)
    fig.savefig(out/'精标疑点示例.png',dpi=100)
    plt.close(fig)
def examples():
    a=rows(folder/'release.csv')
    cand=[]
    for mode in ('zig','end'):
        for r in sorted(a,key=lambda x:int(x[mode+'_vec'])-int(x[mode+'0']))[:14]:
            if r['px']=='0' or r['pending']=='1':continue
            i=r['image'];mask=np.array(Image.open(root/r['input']));vec=read(folder/'centerlines'/(i+'.json'))['paths']
            options=[]
            for (p,l,rr),v in zip(chains(mask)[0],vec):
                q=np.array(v['xy'])
                if len(q)<35:continue
                if mode=='zig':
                    z=issues(simplify(p))[0]
                    if len(z)<2:continue
                    center=simplify(p)[z[len(z)//2]]
                    options.append((len(z),center,p,q))
                else:
                    for side in issues(simplify(p))[1]:
                        if not (l,rr)[side]:continue
                        k=-side
                        options.append((np.linalg.norm(p[k]-q[k]),(p[k]+p[12 if k==0 else -13])/2,p,q))
            if options:
                score,center,p,q=max(options,key=lambda a:a[0])
                if mode=='end' and score<1.5:continue
                cand.append((mode,i,center,p,q))
            if sum(x[0]==mode for x in cand)>=3:break
    print([(x[0],x[1]) for x in cand])
    fig,axes=plt.subplots(len(cand),4,figsize=(16,len(cand)*2.85),facecolor='#101d2d')
    for j,(mode,i,center,p,q) in enumerate(cand):
        im=Image.open(jpg(i));w,h=im.size
        png=chains(np.array(Image.open(folder/'masks'/(i+'.png'))))[0]
        tree=cKDTree(p[np.linalg.norm(p-center,axis=1)<25])
        near=[max((z for z,_,_ in png),key=lambda z:(tree.query(z)[0]<=1.5).sum())]
        x,y=center;span=46 if mode=='zig' else 21
        x=np.clip(x,span*.84,w-1-span*.84);y=np.clip(y,span*.52,h-1-span*.52)
        for k,ax in enumerate(axes[j]):
            ax.imshow(im,interpolation='nearest')
            color=['','#ffce43','#ff91ca','#00f6da'][k]
            for z in [[],[p],near,[q]][k]:
                ax.plot(*z.T,color=color,linewidth=1.6)
                ax.scatter(*z[[0,-1]].T,s=38,color=color,edgecolor='black',lw=.8)
            ax.set_xlim(x-span,x+span);ax.set_ylim(y+span*.64,y-span*.64)
            label=[('折返' if mode=='zig' else '端部')+'  /  '+i,'原 Mask 骨架','候选 PNG 重新提骨架','平滑后中心线候选'][k]
            ax.set_title(label,color='white',fontproperties=font,fontsize=10)
            ax.axis('off')
    plt.subplots_adjust(.01,.01,.99,.975,.02,.19)
    fig.savefig(out/'中心线清洗对比.png',dpi=120)
if __name__=='__main__':
    examples();fine();fine_examples()

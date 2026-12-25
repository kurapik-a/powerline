"""Visualize a positional failure, a corrected cap and a conservative rollback."""
from wire_diagnose import inputs,load,dest,reference,np,cKDTree,read,voc,Image,stats
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
release,fine=inputs()
bg='#0e1c2a'
fig,axes=plt.subplots(3,4,figsize=(14,9.2),facecolor=bg)
def plot_example(row,prefix,kind):
    entry=next(r for r in release if r['image'].startswith(prefix))
    i=entry['image'];doc,parts,old,first=load(entry)
    last=[np.array(p['xy']) for p in read(dest/'centerlines'/(i+'.json'))['paths']]
    ref=reference(fine[i])
    rgb=np.array(Image.open(voc/'JPEGImages'/(i+'.jpg')))
    if kind==0:
        center=np.array([378,119])
        idx=np.argmin([np.min(np.linalg.norm(p-center,axis=1)) for p in old])
        span=16
    else:
        opts=[]
        for k,(_,l,r) in enumerate(parts):
            if len(old[k])<32:continue
            for idx,free in [(0,l),(-1,r)]:
                if not free:continue
                p,q,s=[v[k][idx] for v in [old,first,last]]
                gain=np.linalg.norm(p-s) if kind==1 else np.linalg.norm(q-s)
                if kind==1 and stats(old[k])[1]<=stats(last[k])[1]:continue
                if kind==2 and stats(first[k])[1]>=stats(last[k])[1]:continue
                opts.append((gain,k,idx))
        gain,idx,side=max(opts)
        center=old[idx][side];span=25
    x,y=center;w=rgb.shape[1];h=rgb.shape[0]
    x=np.clip(x,span*.8,w-1-span*.8);y=np.clip(y,span*.8,h-1-span*.8)
    print(i,idx,center)
    for col,ax in enumerate(axes[row]):
        ax.imshow(rgb,interpolation='nearest')
        if col:
            p=[old,first,last][col-1][idx]
            color=['','#ffca4a','#fb8592','#03f6cc'][col]
            ax.plot(*p.T,color=color,lw=1.65)
            ax.scatter(*p[[0,-1]].T,s=39,c=color,edgecolors=bg,zorder=4)
            ax.scatter(*ref.T,s=4,c='white',edgecolor=bg,linewidth=.25,zorder=3)
        ax.set_xlim(x-span,x+span);ax.set_ylim(y+span*1.05,y-span*1.05)
        ax.axis('off')
        title=[[('521   |   双线共用骨架，已屏蔽'),('373   |   自由端校正'),('1740   |   保留原端部')][row],
               '输入骨架','第一版','第二版'][col]
        ax.set_title(title,color='white',fontproperties=font,fontsize=11,pad=5)
plot_example(0,'521_',0)
plot_example(1,'373_',1)
plot_example(2,'1740_',2)
plt.subplots_adjust(.015,.045,.985,.965,.01,.16)
fig.text(.5,.012,'白点为人工精标采样点   ·   彩线为同一骨架链   ·   圆点为链端   ·   局部放大，未画出其他候选链',ha='center',color='white',fontproperties=font,fontsize=11)
fig.savefig(dest/'定位对比.png',dpi=100)

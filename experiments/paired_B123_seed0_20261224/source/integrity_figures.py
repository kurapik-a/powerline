from integrity import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
docs=load_documents()[0]['val']
def render(name,title,sub,id,box,s,focus,marks,heat=False):
    d=next(d for d in docs if id in d['image_id'])
    rgb=np.asarray(Image.open(d['image_path']).convert('RGB'))
    a,b,c,e=box
    fig,axes=plt.subplots(1,4,figsize=(14,3.45*(e-b)/(c-a)+1.3),facecolor='#101c2d')
    fig.subplots_adjust(.018,.52/fig.get_figheight(),.982,1-.84/fig.get_figheight(),.035,0)
    fig.text(.02,1-.30/fig.get_figheight(),title,fontproperties=font,color='white',fontsize=16)
    fig.text(.02,.16/fig.get_figheight(),sub,fontproperties=font,color='#bdd4ec',fontsize=11)
    paths=pred(d,s)
    for k,ax in enumerate(axes):
        ax.set_title(['原图','人工标注  ·  黄','中心线热图' if heat else '预测路径  ·  分色','叠加  ·  黄标注 / 青预测'][k],fontproperties=font,color='#dbe7ff',fontsize=12)
        if heat and k==2:ax.imshow(np.load(out/f'heat{s}.npy'),cmap='inferno',vmin=0,vmax=1)
        else:ax.imshow(rgb)
        def draw(p,col,lw,ends):
            ax.plot(*p.T,color=col,lw=lw,path_effects=[pe.withStroke(linewidth=lw+1,foreground='#15182999')])
            if ends:ax.scatter(*p[[0,-1]].T,s=20,c=col,edgecolors='#141d29',linewidths=.7,zorder=4)
        if k in [1,3]:
            for i,j,g in gt(d):draw(g,'#ffdc32',2.6 if k==3 else 1.8,True)
        if k==3 or k==2 and not heat:
            for j,p in enumerate(paths):
                col=['#00cffa','#f54679','#6f50fa','#47ef98','#ff902e'][j%5] if k==2 else '#00e5ff'
                if j in focus and k==2:col=focus[j]
                draw(np.array(p),col,1.25 if k==3 else 1.6,k==2)
        if k==3:
            for x,y,r in marks:ax.add_patch(plt.Circle((x,y),r,fill=False,color='#fa3662',lw=1.6))
        ax.set(xlim=(a,c),ylim=(e,b));ax.axis('off')
    fig.savefig(out/(name+'.png'),dpi=125);plt.close(fig)
render('01_building','01   建筑背景下的漏检    /    063014   ·   Seed 0','红圈内标注仍然连续，热图已经变暗。右图还可见偏离标注的竖直预测。','063014',(170,292,470,626),0,{},[(291,507,29)],True)
render('02_end','02   末端偏离    /    063014   ·   Seed 0','标注末端向右上回弯，预测在弯底停止。端点间距 26.5 px，圆点为各自路径端点。','063014',(115,385,234,493),0,{},[(195,455,19)])
render('03_branch','03   疑似伪分支    /    063014   ·   Seed 2','粉色短路径从斜线附近沿楼体边缘向上延伸。它是独立路径，未标为真实分叉。','063014',(39,435,128,530),2,{5:'#ff2868',3:'#00d9ff'},[(82,486,15)])
render('04_overlap','04   重复覆盖与断段    /    183215   ·   Seed 0','不同颜色代表独立路径。顶部多条路径并行，中间又有断口。相同可见片段最长连续重复覆盖 72 个采样点。','183215',(418,0,592,179),0,{17:'#ff2868',18:'#00e5ff',19:'#7b4bff'},[(513,45,29),(504,100,12)])
render('05_split','05   覆盖连续，但路径被拆开    /    063014   ·   Seed 1','三条路径合计覆盖 99.3%，单条路径最高仅 42.4%。颜色表示路径，非物理导线 ID。','063014',(0,350,222,575),1,{0:'#00cded',1:'#ef2964',3:'#7b4bff'},[(52,455,10),(84,499,10)])



fig,ax=plt.subplots(5,1,figsize=(12,22))
for a,p in zip(ax,sorted(out.glob('0*.png'))):
    a.imshow(Image.open(p));a.axis('off')
plt.subplots_adjust(0,0,1,1,0,0);plt.savefig(out/'review.png',dpi=125)

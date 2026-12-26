from guard import *
from paired import compact
import pandas as pd
manifest=json.loads((D/'m4a.json').read_text())
rows=[]
for group in ('L40','L41','L42','C00','C01','C02'):
    b,_=load(D/group/'train.pkl')
    index=selected(group)
    for m in manifest:
        reg,iid=m['regime'],m['image_id']
        if reg!='M4A-LowContrast':continue
        info,extra=index[reg,iid]
        d,_,ps,_,cand=load(D/group/(reg+'_'+iid+'.pkl'))
        cap=rebuild(info,extra,b,cand)
        st=edge_data(ps,cand,cap,extra)
        t=np.array(m['tangent']);n=np.array([-t[1],t[0]])
        for arm,sel in [('cap72',cap),('pair',compact(cap,st)),('pairPlus',compact(cap,st,True)),('anchored',compact(cap,st,'anchored'))]:
            for (a,c),z in st.items():
                if (a,c) not in sel:continue
                delta=(cand[-1][a]['pos']+cand[-1][c]['pos'])/2-np.array(m['center_xy'])
                margin=max(abs(t@delta)-m['half_gap_px'],abs(n@delta)-m['half_height_px'])
                u,v=info['owners'][a//2],info['owners'][c//2]
                rows.append(dict(group=group,arm=arm,image=iid,a=a,b=c,margin=margin,
                    label='unknown' if min(u,v)<0 else 'same' if u==v else 'cross'))
old.write_csv(W/'low_contrast_local.csv',rows)
x=pd.DataFrame(rows)
for k in (0,12,25):
    print(k,x[x.margin<=k].groupby([x.group.str[:2],'arm','label']).size().unstack())

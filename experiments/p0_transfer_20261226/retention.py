from ttfit import *
from reeval_b0_full import extra,score_image
from links import csvout
_,va=old.load_confirmed_docs()
model=model0()
model.load_state_dict(torch.load(O/'transfer.pt',map_location='cpu',weights_only=True))
stats=[]
for label in ['v20','transfer']:
    rows=[];empty=0;arc=0.
    for d in va:
        i=d['image_id']
        m=load(O/f'cache/v20/val_{i}.pkl')[0] if label=='v20' else predict_maps(model,np.array(Image.open(d['image_path']).convert('RGB')))
        ps,_=trace_maps(m,.35,12.)
        rows.append(score_image(d,ps)[0])
        if not d['instances']:
            empty+=len(ps)
            arc+=sum(np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in ps)
    rec=extra(rows)
    stats.append(dict(name=label,empty=empty,arc=round(arc,1),**{k:round(rec[k]*100,2) for k in ('f1_2','f1_4','short_recall4')}))
print(stats)
csvout(O/'retention.csv',stats)

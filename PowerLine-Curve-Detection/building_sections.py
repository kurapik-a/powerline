from integrity import *
from scipy.ndimage import map_coordinates
d=load_documents()[0]['val'][7]
g=gt(d)[0][2]
assert len(g)==668
gray=np.array(Image.open(d['image_path']).convert('RGB'))@[.299,.587,.114]
t=np.gradient(g,axis=0);normal=t[:,::-1]*[-1,1]/np.linalg.norm(t,axis=1)[:,None]
def sample(a,k=0):return map_coordinates(a,(g+k*normal).T[::-1],order=1)
delta=(sample(gray,4)+sample(gray,-4))/2-sample(gray)
rows=[]
for seed in range(3):
    p=np.concatenate([sample_line(path,1)[0] for path in pred(d,seed)])
    hit=cKDTree(p).query(g)[0]<=4
    heat=sample(np.load(out/f'heat{seed}.npy'))
    for name,a,b in [('sky',200,330),('wall_top',350,450),('wall_lower',450,590),('bend',590,668)]:
        z=slice(a,b)
        row=dict(seed=seed,section=name,start=a,stop=b,covered=hit[z].sum(),n=b-a,heat=heat[z].mean(),contrast=abs(delta[z]).mean(),darker=(delta[z]>0).mean())
        rows.append(row)
        print(seed,name,row['covered'],round(row['heat'],3),round(row['contrast'],2),round(row['darker'],2))
write('sections',rows)

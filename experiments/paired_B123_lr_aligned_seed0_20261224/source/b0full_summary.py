import csv
from pathlib import Path
folder=Path(__file__).resolve().parents[1]/'experiments/b0full_diagnosis_v1'
from collections import Counter
rows=list(csv.DictReader(open(folder/'fragments.csv',encoding='utf-8-sig')))
allrows=[r for r in rows if r['region']=='all']
groups={'all':allrows,'short':[r for r in allrows if r['short']=='True'],'long':[r for r in allrows if r['short']=='False']}
for k in ['031501','032001','063014','020214']:
 groups[k]=[r for r in allrows if k in r['image']]
for k in ['facade','outside']:groups[k]=[r for r in rows if r['region']==k]
for i in range(6):groups['b'+str(i)]=[r for r in groups['063014'] if int(r['i'])==i]
def sm(g,k):return sum(float(r[k]) for r in g)
def line(g):
 a=[int(sm(g,k)) for k in 'n miss weak trace length_loss below015 recover015 newloss015'.split()]
 for prefix in ['miss_','hit_']:
  n=sm(g,prefix+'pairs')
  a+=[int(n)]+[round(sm(g,prefix+k)/max(1,n),3) for k in 'early decoder raw fused head contrast'.split()]
 return a

trace=list(csv.DictReader(open(folder/'trace.csv',encoding='utf-8-sig')))
assert len(trace)==len(allrows)==684
for r,t in zip(allrows,trace):
 assert all(r[k]==t[k] for k in ['seed','image','i','j','weak','short']) and int(r['trace'])==sum(int(t[k]) for k in ['ridge_absent','no_path','shift']) and r['length_loss']==t['length']
 r.update(t)
for i in [7,14,15]:groups['020214_'+str(i)]=[r for r in groups['020214'] if int(r['i'])==i]
with open(folder/'summary.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow('group seed points missed low_heat trace length_loss below015 recovered015 newmiss015 miss_pairs early decoder raw fused head contrast hit_pairs early_hit decoder_hit raw_hit fused_hit head_hit contrast_hit mean_peak_miss ridge_absent no_path shift'.split())
 for k,g in groups.items():
  for seed in ['all','0','1','2']:
   a=[r for r in g if seed=='all' or r['seed']==seed]
   z=line(a)
   assert z[1]==sum(z[2:5])
   w.writerow([k,seed,*z,sm(a,'peak_sum')/max(1,z[1]),*[int(sm(a,j)) if j in a[0] else '' for j in ['ridge_absent','no_path','shift']]])

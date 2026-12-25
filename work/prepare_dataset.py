from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scipy.fft import dctn
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
import hashlib,json,csv,re,shutil,concurrent.futures,collections,time

SRC=Path(r'D:\实验室\项目\线路舞动\输电线舞动部署代码\UNet\data\training\VOCdevkit\VOC2007')
DEST=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024')
OLD=Path(r'C:\Users\DuHongTai\Documents\Codex\2026-10-24\referenced-chatgpt-conversation-this-is-an\outputs')
SEED=20261024
def dump(p,data):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def scan(p):
    im=Image.open(p).convert('RGB');a=np.asarray(im);m=Image.open(SRC/'SegmentationClass'/(p.stem+'.png'));ma=np.asarray(m)
    assert im.size==m.size and set(np.unique(ma))<= {0,1}
    sm=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    freq=dctn(sm,norm='ortho')[:8,:8].ravel()[1:];ph=freq>np.median(freq)
    flat=sm.ravel()-sm.mean();norm=np.linalg.norm(flat);flat/=max(norm,1e-6)
    edge=ndi.gaussian_gradient_magnitude(np.asarray(im.convert('L').resize((48,36)),dtype=float),1)
    edge/=max(np.linalg.norm(edge),1e-6)
    col=np.asarray(im.resize((8,6)),dtype=float).ravel()/255
    return {'id':p.stem,'width':im.width,'height':im.height,'image_hash':hashlib.sha256(a.tobytes()+str(im.size).encode()).hexdigest(),'mask_hash':hashlib.sha256(ma.tobytes()+str(ma.shape).encode()).hexdigest(),'file_hash':hashlib.sha256(p.read_bytes()).hexdigest(),'mask_file_hash':hashlib.sha256((SRC/'SegmentationClass'/(p.stem+'.png')).read_bytes()).hexdigest(),'brightness':float(sm.mean()),'contrast':float(sm.std()),'foreground_fraction':float((ma==1).mean()),'phash':ph,'flat':flat,'features':np.r_[flat*2,edge.ravel()*2,col/np.sqrt(len(col))]}

if __name__=='__main__':
    if DEST.exists():raise SystemExit('Destination already exists; refusing to overwrite')
    DEST.mkdir();audit=DEST/'audit';audit.mkdir();voc=DEST/'VOCdevkit'/'VOC2007'
    for sub in ['JPEGImages','SegmentationClass','ImageSets/Segmentation']:(voc/sub).mkdir(parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:rows=list(ex.map(scan,sorted((SRC/'JPEGImages').glob('*.jpg'))))
    groups=collections.defaultdict(list)
    for r in rows:groups[r['image_hash']].append(r)
    kept=[];dedup=[];conflicts=[]
    for group in groups.values():
        group.sort(key=lambda r:(len(r['id']),r['id']))
        r=group[0];r['duplicates']=[x['id'] for x in group];r['mask_conflict']=len({x['mask_hash'] for x in group})>1;kept.append(r)
        for x in group:
            dedup.append({'source_id':x['id'],'canonical_id':r['id'],'retained':x is r,'mask_conflict':r['mask_conflict'],'image_hash':r['image_hash'],'source_mask_hash':x['mask_hash']})
            if x is not r:
                target=DEST/'annotation_conflicts'/r['id'];target.mkdir(parents=True,exist_ok=True)
                shutil.copy2(SRC/'SegmentationClass'/(x['id']+'.png'),target/(x['id']+'.png'))
                conflicts.append({'canonical_id':r['id'],'alternative_id':x['id'],'alternative_mask':str((target/(x['id']+'.png')).relative_to(DEST)).replace('\\','/'),'policy':'canonical shortest filename; unresolved annotation conflict'})
        shutil.copy2(SRC/'JPEGImages'/(r['id']+'.jpg'),voc/'JPEGImages'/(r['id']+'.jpg'))
        shutil.copy2(SRC/'SegmentationClass'/(r['id']+'.png'),voc/'SegmentationClass'/(r['id']+'.png'))
    kept.sort(key=lambda r:r['id']);N=len(kept);parent=list(range(N))
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[b]=a
    ph=np.array([r['phash'] for r in kept]);flat=np.array([r['flat'] for r in kept],dtype=np.float32);links=[]
    # Conservative same-layout / near-duplicate grouping. No near-duplicate is deleted.
    for i,r in enumerate(kept):
        if r['contrast']<6:continue
        ham=np.sum(ph[:i]!=ph[i],axis=1);cand=np.flatnonzero(ham<=8)
        for j in cand:
            other=kept[j]
            if other['contrast']<6 or abs(r['width']/r['height']-other['width']/other['height'])>.025:continue
            corr=float(flat[i]@flat[j])
            if corr>=.93:
                union(i,int(j));links.append({'id_a':r['id'],'id_b':other['id'],'phash_hamming':int(ham[j]),'gray_cosine':round(corr,6)})
    gs=collections.defaultdict(list)
    for i in range(N):gs[find(i)].append(i)
    gs=sorted(gs.values(),key=lambda g:(-len(g),kept[g[0]]['id']))
    rng=np.random.default_rng(SEED);target=np.array([.7,.15,.15])*N;counts=np.zeros(3,dtype=int);names=['train','val','test'];assignment={}
    for k,g in enumerate(gs):
        # Largest-first bin packing, normalize count deviation by split target.
        costs=[]
        for split in range(3):
            c=counts.copy();c[split]+=len(g);costs.append(float(np.sum((c-target)**2/target))+float(rng.uniform(0,1e-8)))
        sp=int(np.argmin(costs));counts[sp]+=len(g)
        for i in g:kept[i]['group_id']=f'G{k+1:04d}';kept[i]['split']=names[sp]
    for sp in names+['trainval']:
        ids=[r['id'] for r in kept if r['split']==sp or (sp=='trainval' and r['split'] in ['train','val'])]
        (voc/'ImageSets'/'Segmentation'/(sp+'.txt')).write_text('\n'.join(ids)+'\n',encoding='utf-8')
    # Use diverse appearance clusters plus explicit quality / resolution coverage.
    features=np.array([r['features'] for r in kept]);km=KMeans(n_clusters=35,random_state=SEED,n_init=10).fit(features)
    topo={r['id']:r for r in csv.DictReader((OLD/'topology_flags.csv').open(encoding='utf-8-sig'))}
    for i,r in enumerate(kept):
        r['appearance_cluster']=int(km.labels_[i]);r['branches']=int(topo[r['id']]['branch_clusters']);r['interior_endpoints']=int(topo[r['id']]['interior_endpoints']);r['simple_long_components']=int(topo[r['id']]['simple_long_components'])
    selected=[];reasons=collections.defaultdict(list)
    def add(i,why):
        if i not in selected:selected.append(i)
        reasons[i].append(why)
    # One medoid-like sample per appearance cluster.
    for c in range(35):
        ix=np.flatnonzero(km.labels_==c);i=int(ix[np.argmin(np.linalg.norm(features[ix]-km.cluster_centers_[c],axis=1))]);add(i,'appearance_cluster_representative')
    for res in sorted({(r['width'],r['height']) for r in kept}):
        ix=[i for i,r in enumerate(kept) if (r['width'],r['height'])==res]
        add(min(ix,key=lambda i:abs(kept[i]['brightness']-120)),f'resolution_{res[0]}x{res[1]}')
    empties=[i for i,r in enumerate(kept) if r['foreground_fraction']==0]
    for i in sorted(empties,key=lambda i:kept[i]['brightness'])[::max(1,len(empties)//3)][:3]:add(i,'empty_mask_review')
    for tag,key,pool,count in [
        ('high_branch_complexity',lambda i:-kept[i]['branches'],range(N),8),
        ('many_internal_endpoints',lambda i:-kept[i]['interior_endpoints'],range(N),8),
        ('annotation_conflict',lambda i:-kept[i]['branches'],[i for i,r in enumerate(kept) if r['mask_conflict']],8),
        ('dark_image',lambda i:kept[i]['brightness'],[i for i,r in enumerate(kept) if r['foreground_fraction']>0],4),
        ('snow_named_sample',lambda i:-kept[i]['branches'],[i for i,r in enumerate(kept) if r['id'].startswith('snow')],6),
        ('simple_paths',lambda i:-kept[i]['simple_long_components'],[i for i,r in enumerate(kept) if r['branches']==0],8)]:
        seen=set();ct=0
        for i in sorted(pool,key=key):
            if kept[i]['group_id'] in seen:continue
            seen.add(kept[i]['group_id']);add(i,tag);ct+=1
            if ct>=count:break
    # Add farthest appearance samples, prefer underrepresented near-duplicate groups.
    while len(selected)<100:
        distance=np.min(np.sum(features*features,axis=1)[:,None]+np.sum(features[selected]*features[selected],axis=1)[None,:]-2*features@features[selected].T,axis=1)
        gc=collections.Counter(kept[i]['group_id'] for i in selected)
        distance/=np.array([1+gc[r['group_id']] for r in kept]);distance[selected]=-1;i=int(np.argmax(distance));add(i,'appearance_diversity')
    if len(selected)>100:raise RuntimeError('Seed selection exceeds 100')
    selected.sort(key=lambda i:(kept[i]['appearance_cluster'],kept[i]['id']))
    review=DEST/'review100';review.mkdir();selection=[]
    for rank,i in enumerate(selected,1):
        r=kept[i];selection.append({'index':rank,'id':r['id'],'split':r['split'],'group_id':r['group_id'],'appearance_cluster':r['appearance_cluster'],'width':r['width'],'height':r['height'],'brightness':round(r['brightness'],2),'mask_conflict':r['mask_conflict'],'branch_clusters':r['branches'],'interior_endpoints':r['interior_endpoints'],'selection_reasons':';'.join(reasons[i])})
    csvwrite(review/'selection.csv',selection);dump(review/'selection.json',selection)
    serial=[{k:v for k,v in r.items() if k not in ['phash','flat','features']} for r in kept]
    dump(audit/'manifest.json',serial);csvwrite(audit/'dedup_mapping.csv',dedup);csvwrite(audit/'annotation_conflicts.csv',conflicts);csvwrite(audit/'near_duplicate_links.csv',links)
    csvwrite(audit/'split_manifest.csv',[{'id':r['id'],'split':r['split'],'group_id':r['group_id'],'mask_conflict':r['mask_conflict'],'appearance_cluster':r['appearance_cluster']} for r in kept])
    stats={'source':str(SRC),'destination':str(DEST),'source_images':len(rows),'retained_images':N,'removed_duplicate_copies':len(rows)-N,'annotation_conflict_groups':sum(r['mask_conflict'] for r in kept),'canonical_mask_policy':'Shortest source filename, lexical tie-break. Conflicts UNRESOLVED; alternative masks retained.','split_seed':SEED,'target_ratio':[.7,.15,.15],'actual_split_counts':dict(zip(names,map(int,counts))),'group_count':len(gs),'largest_group_sizes':[len(g) for g in gs[:20]],'near_duplicate_link_count':len(links),'grouping_rule':'8-bit-neighborhood? NO. 63-bit pHash Hamming <=8 AND normalized 32x32 grayscale cosine >=0.93; contrast>=6; aspect-ratio difference<=0.025. Connected components kept in same split.','selection_count':len(selection),'selection_split_counts':dict(collections.Counter(x['split'] for x in selection)),'selection_resolution_counts':dict(collections.Counter(f"{x['width']}x{x['height']}" for x in selection)),'selection_empty_masks':sum(kept[i]['foreground_fraction']==0 for i in selected)}
    stats['grouping_rule']=stats['grouping_rule'].replace('8-bit-neighborhood? NO. ','')
    dump(audit/'preparation_summary.json',stats)
    # Full source/copy verification, exact duplicate exclusion and grouping separation.
    assert len({r['image_hash'] for r in kept})==N
    for r in kept:
        for folder,ext,key in [('JPEGImages','.jpg','file_hash'),('SegmentationClass','.png','mask_file_hash')]:
            assert hashlib.sha256((voc/folder/(r['id']+ext)).read_bytes()).hexdigest()==r[key]
            assert hashlib.sha256((SRC/folder/(r['id']+ext)).read_bytes()).hexdigest()==r[key]
    for group in gs:assert len({kept[i]['split'] for i in group})==1
    assert sum(counts)==N and len(selection)==100
    dump(audit/'verification.json',{'copy_sha256_verified':True,'retained_source_files_unchanged':True,'unique_decoded_images':N,'split_overlap_ids':0,'split_overlap_exact_images':0,'split_overlap_near_duplicate_groups':0,'selection_unique_images':100})
    print(json.dumps(stats,ensure_ascii=True,indent=2),flush=True)

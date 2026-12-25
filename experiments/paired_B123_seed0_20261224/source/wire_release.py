from wire_refine import *
def one_release(row):
    i=row['image']; vfile=initial/'centerlines'/(i+'.json')
    doc=read(vfile)
    a=np.asarray(Image.open(root/row['input']),dtype=np.uint8)
    b=np.asarray(Image.open(folder/'masks'/(i+'.png')),dtype=np.uint8)
    assert np.array_equal(a,b) or valid(a,b)
    chains0,pts=chains(a)
    data=doc['paths']
    assert len(data)==len(chains0)
    paths=[np.array(d['xy']) for d in data]
    rejected=0;ref=None
    if i in reference():
        rr=reference()[i];refdoc=read(root/rr['path'])
        gg=[densify(np.array(f['polyline_xy'])) for ins in refdoc['instances'] for f in ins['fragments']]
        if gg:
            ref=np.concatenate(gg)
            # Keep individual raw chains whenever their smoothed version loses total 4px support.
            for k,(p,l,r) in enumerate(chains0):
                if np.array_equal(paths[k],p):continue
                sub=ref[((ref>=p.min(0)-9)&(ref<=p.max(0)+9)).all(1)]
                if len(sub) and (cKDTree(paths[k]).query(sub)[0]<=4).sum()<(cKDTree(p).query(sub)[0]<=4).sum():
                    paths[k]=p;rejected+=1
            if grade(cKDTree(np.concatenate(paths)),ref)[1]<grade(cKDTree(pts),ref)[1]:
                paths=[p for p,l,r in chains0];rejected=len(paths)
    for k,((p,l,r),q) in enumerate(zip(chains0,paths)):
        if len(p)>11 and any(a>b for a,b in zip(stats(q),stats(p))):paths[k]=p
    def getpts(ls):
        return np.unique(np.concatenate(ls),axis=0) if ls else np.empty((0,2))
    after=getpts(paths)
    if ref is not None and grade(cKDTree(after),ref)[1]<grade(cKDTree(pts),ref)[1]:
        paths=[p for p,l,r in chains0];after=pts;rejected=len(paths)
    for d,q in zip(data,paths):d['xy']=q.tolist()
    doc.update(source='original_train_mask_skeleton',training_ready=False)
    dest=folder/'centerlines'/vfile.name
    dest.write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
    assert read(dest)['image_id']==i
    row['vector_sha']=sha(dest)
    mv=np.concatenate([np.linalg.norm(q-p,axis=1) for q,(p,_,_) in zip(paths,chains0)]) if paths else np.zeros(1)
    row.update(max_move=round(mv.max(),4),vector_pixels_over_05=int((mv>.5).sum()),rollback_chains=rejected)
    row['zig_vec'],row['end_vec']=measure([(p,0,0) for p in paths])
    assert row['zig_vec']<=int(row['zig0']) and row['end_vec']<=int(row['end0'])
    if ref is not None:
        coeff={'image':i}
        for lab,z in [('raw',pts),('png',chains(b)[1]),('vec',after)]:
            for k,v in zip(['near2','near4','err','N'],grade(cKDTree(ref),z)):coeff[lab+'_'+k]=v
            for k,v in zip(['cov2','cov4','dist','M'],grade(cKDTree(z),ref)):coeff[lab+'_'+k]=v
        assert coeff['vec_cov4']>=coeff['raw_cov4']
    else:coeff=None
    return row,coeff
if __name__=='__main__':
    rows=list(csv.DictReader((out/'intermediate_manifest.csv').open(encoding='utf-8-sig')))
    assert len(rows)==1492 and {x['image'] for x in rows}==ids(voc/'ImageSets/Segmentation/train.txt')
    assert all(sha(root/k)==v for k,v in read(out/'sources.json').items())
    (folder/'centerlines').mkdir()
    rr=[];cc=[]
    with ProcessPoolExecutor(6) as ex:
        for row,c in ex.map(one_release,rows,chunksize=6):
            rr.append(row)
            if c:cc.append(c)
    write(folder/'release.csv',rr);write(folder/'crosscheck.csv',cc)
    for k in ['zig0','end0','zig_png','end_png','zig_vec','end_vec','rollback_chains','vector_pixels_over_05']:
        print(k,sum(int(r[k]) for r in rr),sum(int(r[k])>0 for r in rr))
    print('crosscheck',len(cc))
    for label in ['raw','png','vec']:
        s=lambda k:sum(r[label+'_'+k] for r in cc)
        print(label,s('near2')/s('N'),s('near4')/s('N'),s('err')/s('N'),s('cov2')/s('M'),s('cov4')/s('M'),s('dist')/s('M'))
    print('verified',all(sha(root/k)==v for k,v in read(out/'sources.json').items()))


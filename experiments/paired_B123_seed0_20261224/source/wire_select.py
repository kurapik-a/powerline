"""Conservative treatment of chains touching junctions, before any reference check."""
from wire_diagnose import inputs,reference,load,dest,write,stats,np
from wire_ridge import make
from wire_variants import metrics,report,allowed

def conservative(p,q,l,r):
    if np.array_equal(p,q) or (l and r):return q
    # A skeleton between two junctions can run midway between adjacent wires.
    # Only change the end neighborhood or a confirmed oscillation there.
    t=np.arange(len(p))
    d=np.minimum(t if l else t*0+len(t),len(t)-1-t if r else len(t))
    cap=np.clip((22-d)/10,0,1)[:,None]
    z=(p+(q-p)*cap).round(3)
    if stats(q)[0]<stats(z)[0] and allowed(z,q) and allowed(p,q):return q
    if allowed(p,z):return z
    return p

def policy(parts,old,proposed):
    return [conservative(p,q,l,r) for (_,l,r),p,q in zip(parts,old,proposed)]

if __name__=='__main__':
    release,fine=inputs()
    records=[]
    for r in release:
        i=r['image']
        if i not in fine:continue
        ref=reference(fine[i])
        if ref is None:continue
        doc,parts,old,first=load(r)
        gains=[0,.25,.5,.75]
        opts=make(doc,parts,old,gains)
        for name,paths in [('raw',old),*zip(gains,opts)]:
            records.append(dict(image=i,method=name,**metrics(policy(parts,old,paths),ref)))
    write(dest/'topology.csv',records)
    report(records)

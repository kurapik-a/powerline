from paired_eval import *
def accept_edge(x,level):
    d=x['gap']
    # Near-coincident endpoints with a short stub have unreliable identity.
    if d<.5:return not (x['lo']<28 and x['par']>.99)
    # Two-sided local competition requires either an angular disagreement or weak support.
    if d<10 and x['far']<6 and (x['lo']<20 or (x['cos']<.95 and d>2)):return False
    if 10<=d<25 and x['heat']>.5 and x['par']<.985 and x['lo']<24:return False
    if level==1 and x['near']<5 and d>3 and x['lat']>3 and x['par']<.98:return False
    return True
def options(rec):
    ps,n,base,sel,z,cache=rec
    for e,x in z.items():x['near'],x['far']=features_at(ps,e)
    for level,mode in enumerate(['balanced','balanced_plus']):
        yield mode,ps,{e:v for e,v in sel.items() if e not in z or accept_edge(z[e],level)}
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag,options,'bal_')

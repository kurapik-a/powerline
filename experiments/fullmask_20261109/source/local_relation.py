"""Learn endpoint compatibility from training identities and controlled visible cuts."""
import numpy as np
import torch
from torch import nn
from local_data import sample_line
from local_graph import candidate_edges,geometry_prob


class RelationHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(21,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
        self.register_buffer('mean',torch.zeros(21));self.register_buffer('std',torch.ones(21))
    def forward(self,x):return self.net((x-self.mean)/self.std).flatten()
    @torch.no_grad()
    def probability(self,x):
        if not len(x):return np.empty(0)
        return self(torch.as_tensor(x,device=self.mean.device)).sigmoid().cpu().numpy()


def controlled_chunks(doc,seed=0):
    rng=np.random.default_rng(seed);paths=[];identities=[];metadata=[];true_pairs=[]
    for ii,ins in enumerate(doc['instances']):
        for fi,frag in enumerate(ins['fragments']):
            dense,_=sample_line(frag['polyline_xy'],1.);start=0;previous=None
            gap=int(rng.choice([4,16,32,64]));size=40
            while start<len(dense)-11:
                end=min(start+size,len(dense));idx=len(paths)
                paths.append(dense[start:end]);identities.append(ii);metadata.append((ii,fi,start,end))
                if previous is not None:true_pairs.append((2*previous+1,2*idx))
                previous=idx;start=end+gap
    return paths,identities,metadata,true_pairs


def relation_examples(doc,maps,seed=0):
    paths,ids,meta,true_pairs=controlled_chunks(doc,seed)
    edges,x=candidate_edges(paths,maps)
    y=np.asarray([ids[a//2]==ids[b//2] for a,b in edges],np.float32)
    available={tuple(sorted(e)) for e in edges}
    stats={'image_id':doc['image_id'],'chunks':len(paths),'candidate_pairs':len(edges),'positive_pairs':int(y.sum()),
           'consecutive_cut_pairs':len(true_pairs),'consecutive_cut_pairs_in_candidates':sum(tuple(sorted(e)) in available for e in true_pairs)}
    return x,y,stats,(paths,ids,edges,true_pairs)


def fit_relation(examples,seed=0,steps=400):
    torch.manual_seed(seed)
    x=np.concatenate([e[0] for e in examples]);y=np.concatenate([e[1] for e in examples])
    if not len(x) or not y.any() or y.all():raise ValueError('Relation training needs positive and hard-negative candidates')
    head=RelationHead().cuda();tx=torch.from_numpy(x).cuda();ty=torch.from_numpy(y).cuda()
    head.mean.copy_(tx.mean(0));head.std.copy_(tx.std(0).clamp_min(.05))
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-3)
    weight=(len(y)-y.sum())/y.sum();criterion=nn.BCEWithLogitsLoss(pos_weight=ty.new_tensor(float(weight)))
    history=[];generator=torch.Generator().manual_seed(seed)
    for step in range(steps):
        index=torch.randint(len(tx),(min(2048,len(tx)),),generator=generator).cuda()
        opt.zero_grad(set_to_none=True);loss=criterion(head(tx[index]),ty[index]);loss.backward();opt.step()
        if not torch.isfinite(loss):raise FloatingPointError('Relation loss')
        if (step+1)%100==0:history.append({'step':step+1,'loss':float(loss.detach())})
    return head,{'train_pairs':len(y),'train_positive_pairs':int(y.sum()),'train_negative_pairs':int((1-y).sum()),'steps':steps,'loss_history':history}

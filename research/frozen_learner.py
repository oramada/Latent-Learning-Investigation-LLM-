"""Learn a frozen episodic representation from device outputs or maze transitions."""

import torch
from torch import nn
from torch.nn import functional as F

from .frozen_twins import ADJ,TABLE,maze_value

SETTINGS={
    'device':{'fields':5,'symbols':8,'records':8,'query_fields':4,'classes':5,'meta_fields':5},
    'maze':{'fields':3,'symbols':16,'records':48,'query_fields':2,'classes':16,'meta_fields':0},
}


class Learner(nn.Module):
    def __init__(self,domain,width=96,layers=2,rule_conditioned=False):
        super().__init__()
        c=SETTINGS[domain]
        self.domain=domain
        size=c['symbols']
        self.width=width
        self.rule_conditioned=rule_conditioned
        if rule_conditioned:
            if domain!='device':
                raise ValueError('Rule conditioning is defined only for devices')
            self.register_buffer('rule_table',torch.tensor(TABLE),persistent=False)
            self.port_head=nn.Linear(width,4)
            self.consistency=nn.Linear(4,width,bias=False)
        self.record=nn.Embedding((size+1)*c['fields'],width)
        self.query=nn.Embedding(size*c['query_fields'],width)
        self.register_buffer('record_offsets',torch.arange(c['fields'])*(size+1),persistent=False)
        self.register_buffer('query_offsets',torch.arange(c['query_fields'])*size,persistent=False)
        self.position=nn.Parameter(torch.randn(c['records']+1,width)*.03)
        self.metadata=nn.Embedding(max(1,c['meta_fields']*size),width)
        self.register_buffer('meta_offsets',torch.arange(c['meta_fields'])*size,persistent=False)
        block=nn.TransformerEncoderLayer(width,4,width*2,dropout=0,batch_first=True,norm_first=True)
        self.encode=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.cross=nn.MultiheadAttention(width,4,dropout=0,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(width*3),nn.Linear(width*3,width),
                                nn.GELU(),nn.Linear(width,c['classes']))

    def hypotheses(self,meta,inputs):
        flip,left,bypass,child,output=meta.unbind(-1)
        left_values=inputs.gather(-1,left[:,None,None].expand(-1,inputs.shape[1],1))
        bypass_values=inputs.gather(-1,bypass[:,None,None].expand(-1,inputs.shape[1],1))
        intermediate=self.rule_table[child[:,None,None],left_values,inputs]
        flip=flip[:,None,None].bool()
        return self.rule_table[output[:,None,None],torch.where(flip,bypass_values,intermediate),
                               torch.where(flip,intermediate,bypass_values)]

    def freeze(self,evidence,metadata):
        encoded=self.record(evidence+self.record_offsets).sum(-2)
        anchor=self.metadata(metadata+self.meta_offsets).sum(-2)
        if self.rule_conditioned:
            implied=self.hypotheses(metadata,evidence[:,:,:4].clamp_max(4))
            matches=(implied==evidence[:,:,4,None]).to(encoded.dtype)
            encoded=encoded+self.consistency(matches)
        tokens=torch.cat((anchor[:,None,:],encoded),dim=1)+self.position
        state=self.encode(tokens)
        if self.rule_conditioned:
            # Public rules and fixed connections are part of the frozen record.
            public=F.pad(metadata.to(state.dtype),(0,self.width-metadata.shape[1]))
            state=torch.cat((state,public[:,None,:]),dim=1)
        return state

    def decode(self,frozen,inputs):
        if self.rule_conditioned:
            meta=frozen[:,-1,:5].long()
            outcomes=self.hypotheses(meta,inputs)
            weights=self.port_head(frozen[:,0,:]).float().softmax(-1)[:,None,:,None]
            probabilities=(F.one_hot(outcomes,num_classes=5)*weights).sum(-2)
            return torch.log(probabilities.clamp_min(1e-7))
        query=self.query(inputs+self.query_offsets).sum(-2)
        focused,_=self.cross(query,frozen,frozen,need_weights=False)
        root=frozen[:,:1,:].expand(-1,query.shape[1],-1)
        return self.head(torch.cat((query,focused,root),dim=-1))

    def forward(self,evidence,metadata,inputs):
        return self.decode(self.freeze(evidence,metadata),inputs)


def inputs_for(rows,domain,arms=('ambiguous','informative')):
    prefix,logs,queries,labels,identity=[],[],[],[],[]
    for row in rows:
        for arm in arms:
            for twin,evidence in enumerate(row['exposure'][arm]):
                logs.append(evidence)
                if domain=='device':
                    prefix.append([*row['public']['motif'],*row['public']['rules']])
                    trials=row['prediction_trials']
                    queries.append([r[0] for r in trials])
                    labels.append([r[1][twin] for r in trials])
                else:
                    prefix.append([])
                    world=[{int(a):t for a,t in edges.items()} for edges in row['worlds'][twin]]
                    trials=[(s,a) for s,edges in ADJ.items() for a in edges]
                    queries.append(trials)
                    labels.append([maze_value(world,s,a) for s,a in trials])
                identity.append((row['pair'],arm,twin))
    return tuple(torch.tensor(t,dtype=torch.long) for t in (logs,prefix,queries,labels)),identity


def masked_history(domain,records,rate,generator):
    fields=SETTINGS[domain]
    mask=torch.rand(records.shape[:2],device=records.device,generator=generator)<rate
    return torch.where(mask[:,:,None],fields['symbols'],records)


def validation_accuracy(model,data):
    records,prefix,queries,labels=data
    model.eval()
    rows=[]
    with torch.inference_mode():
        for start in range(0,len(records),64):
            idx=slice(start,start+64)
            p=model(records[idx],prefix[idx],queries[idx]).float()
            g=labels[idx]
            rows.append(torch.stack(((p.argmax(-1)==g).float(),-p.log_softmax(-1).gather(-1,g[:,:,None]).squeeze(-1)),dim=-1).cpu())
    return torch.cat(rows)


def train(domain,seed,dataset,validation,steps,width,layers,batch,device,rule_conditioned=False):
    torch.manual_seed(seed)
    model=Learner(domain,width,layers,rule_conditioned).to(device)
    parameter_count=sum(p.numel() for p in model.parameters())
    op=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=device.type=='cuda')
    rng=torch.Generator(device=device).manual_seed(seed+7919)
    training=[v.to(device) for v in dataset]
    validation=[v.to(device) for v in validation]
    stats=[]
    for i in range(steps):
        rows=torch.randint(len(training[0]),(batch,),device=device,generator=rng)
        evidence,meta,q,y=(part.index_select(0,rows) for part in training)
        evidence=masked_history(domain,evidence,.05,rng)
        op.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits=model(evidence,meta,q)
            loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        op.step()
        if (i+1)%200==0 or (i+1)==steps:
            values=validation_accuracy(model,validation)
            acc,nll=values.mean((0,1)).tolist()
            stats.append({'step':i+1,'accuracy':acc,'negative_log_likelihood':nll,'training_loss':float(loss.detach())})
            model.train()
    return model.eval(),stats,parameter_count

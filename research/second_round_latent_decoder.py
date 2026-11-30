"""A two-operation decoder control with a frozen, internally predicted child state."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import Decoder


class LatentDecoder(Decoder):
    def __init__(self, config, tokenizer, weights):
        super().__init__(config)
        self.load_state_dict(weights)
        self.child = Decoder(config)
        self.child.load_state_dict(weights)
        self.child.requires_grad_(False)
        self.latent = nn.Embedding(5,config.width)
        self.alpha = tokenizer.lookup['alpha']
        self.beta = tokenizer.lookup['beta']
        self.dot = tokenizer.lookup['.']
        self.register_buffer('end_marker',torch.tensor(tokenizer.ids(('final','output',':'))))
        self.register_buffer('digits',tokenizer.answer_ids('cpu'))
        with torch.no_grad():
            self.latent.weight.copy_(self.token.weight.index_select(0,self.digits)*4.)

    def locate_child(self, ids):
        """Find the first operation's wiring boundary from punctuation and node names."""
        position = torch.arange(ids.shape[1],device=ids.device)
        alpha = ids == self.alpha
        seen_alpha = alpha.cumsum(-1)
        sentence_ends = ((ids==self.dot)&(seen_alpha>0)).cumsum(-1)
        end = ((ids==self.dot)&(sentence_ends==2)&(seen_alpha==2)).long().argmax(-1)
        # A task with hidden wiring has no second alpha before the second sentence ends.
        use = (end>0)&((ids==self.beta)&(position>end[:,None])).any(-1)&(end+3<ids.shape[1])
        return end, use

    @torch.no_grad()
    def child_distribution(self, ids):
        end, use = self.locate_child(ids)
        output = torch.zeros((len(ids),len(self.digits)),device=ids.device)
        if use.any():
            selected = ids[use]
            last = end[use,None]+torch.arange(1,4,device=ids.device)
            selected.scatter_(1,last,self.end_marker.expand(len(selected),-1))
            prefix = selected[:,:int(last.max())+1]
            hidden = self.child.hidden(prefix)[torch.arange(len(prefix),device=ids.device),last[:,-1]]
            logits = F.linear(hidden,self.child.token.weight.index_select(0,self.digits)).float()
            output[use] = logits.softmax(-1)
        return output

    def hidden(self, ids, *, child_probabilities=None):
        end, use = self.locate_child(ids)
        position = torch.arange(ids.shape[1],device=ids.device)
        if child_probabilities is None:
            child_probabilities = self.child_distribution(ids)
        marker = ((position==end[:,None])|((position>end[:,None])&(ids==self.alpha)))&use[:,None]
        state = (child_probabilities @ self.latent.weight)[:,None,:]
        hidden = self.token(ids)+self.position(position)+marker[:,:,None]*state
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden)

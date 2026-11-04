"""Frozen NeuralD visual features followed by a trainable proportional memory."""
from pathlib import Path
import hashlib
import sys
import torch
from torch import nn


class NeuralDTransferSNN(nn.Module):
    def __init__(self,size=256,hidden=128,num_steps=4):
        super().__init__()
        if size!=256: raise ValueError('NeuralD transfer uses its original 256x256 input')
        derivative=Path(__file__).resolve().parents[2]/'Derivative'
        if str(derivative) not in sys.path: sys.path.insert(0,str(derivative))
        from snn_controller import SpikingSatelliteController
        source=SpikingSatelliteController(num_steps=num_steps,hidden_gru=128,learn_beta=True)
        # Reuse the original layer implementations and checkpoint key names.
        self.encoder=nn.ModuleDict({name:getattr(source,name) for name in
            ('conv1','lif1','conv2','lif2','conv3','lif3','pool','flatten','proj')})
        self.encoder.requires_grad_(False)
        self.config=dict(model_type='neurald_transfer',size=size,hidden=hidden,num_steps=num_steps)
        self.gru=nn.GRUCell(128+3,hidden)
        self.gate=nn.Linear(hidden+3,3); self.delta=nn.Linear(hidden+3,3)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-2.)
        nn.init.normal_(self.delta.weight,std=.01);nn.init.zeros_(self.delta.bias)

    def load_derivative_encoder(self,path):
        weights=torch.load(path,map_location='cpu',weights_only=False)
        weights={k.removeprefix('_orig_mod.'):v for k,v in weights.items()}
        selected={k:v for k,v in weights.items() if k.split('.')[0] in self.encoder}
        self.encoder.load_state_dict(selected,strict=True)
        return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    frozen=True,components=list(self.encoder))

    def train(self,mode=True):
        super().train(mode);self.encoder.eval();return self

    def initial(self,batch=1,device=None):
        device=device or next(self.parameters()).device
        return (torch.zeros(0,device=device),torch.zeros(0,device=device),torch.zeros(0,device=device),
                torch.zeros(batch,self.config['hidden'],device=device),torch.zeros(batch,3,device=device))

    @staticmethod
    def detach(state): return tuple(v.detach() for v in state)

    @torch.no_grad()
    def encode(self,x,state):
        m1,m2,m3=state[:3];e=self.encoder;rate=0.;c1=e['conv1'](x)
        for _ in range(self.config['num_steps']):
            s1,m1=e['lif1'](c1,m1)
            s2,m2=e['lif2'](e['conv2'](s1),m2)
            s3,m3=e['lif3'](e['conv3'](s2),m3)
            rate=rate+s3
        visual=e['proj'](e['flatten'](e['pool'](torch.cat((rate/self.config['num_steps'],m3),1))))
        return visual,(m1,m2,m3)

    def forward(self,x,state=None):
        if state is None: state=self.initial(len(x),x.device)
        visual,mem=self.encode(x,state)
        active=x.flatten(1).sum(1,keepdim=True)>0
        prediction,(nh,error)=self.forward_features(visual,active,state[3:])
        return prediction,(*mem,nh,error)

    def forward_features(self,visual,active,state):
        """Same recurrent head for cached frozen-encoder features; no detach."""
        h,error=state
        nh=self.gru(torch.cat((visual,error),1),h)
        features=torch.cat((nh,error),1)
        ne=(1-torch.sigmoid(self.gate(features)))*error+self.delta(features)
        nh=torch.where(active,nh,h);ne=torch.where(active,ne,error)
        return ne,(nh,ne)

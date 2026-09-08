"""Controlled Cal-RLPD actor ablations using the unchanged v20 update equations."""
import copy
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import v20_core as core

class DirectActor(nn.Module):
    def __init__(self,input_dim,width,ff):
        super().__init__()
        self.controller=nn.Sequential(nn.Linear(input_dim,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,18)).to(core.DEVICE)
        nn.init.zeros_(self.controller[-1].weight);nn.init.zeros_(self.controller[-1].bias)
        self.log_std=nn.Parameter(torch.full((18,),-5.,device=core.DEVICE))
        self.register_buffer('u_ff',torch.as_tensor(ff,dtype=torch.float32,device=core.DEVICE))
    def sample(self,features,deterministic=False,previous_action=None,samples=1,**kwargs):
        location=self.controller(features)+torch.atanh((self.u_ff/.6).clamp(-.99999,.99999))
        if samples!=1:location=location.unsqueeze(0).expand(samples,*location.shape)
        ls=self.log_std.clamp(-6,-4).expand_as(location)
        eps=torch.zeros_like(location) if deterministic else torch.randn_like(location)
        z=location+ls.exp()*eps
        logp=(-.5*(eps.square()+2*ls+math.log(2*math.pi))-2*(math.log(2)-z-F.softplus(-2*z))-math.log(.6)).sum(-1)
        return .6*z.tanh(),logp,None

class MainAgent(core.Agent):
    def __init__(self,args,data,method,prior):
        self.method=method
        if method in ('Cal-RLPD-KMPC','Cal-RLPD-lift'):
            super().__init__(args,data)
            assert all(isinstance(self.actor.controller[i],nn.GELU) for i in (1,3))
            assert [self.actor.controller[i].out_features for i in (0,2)]==[256,256]
            if method=='Cal-RLPD-lift':
                ff=self.actor.u_ff.detach().cpu().numpy()
                assert np.allclose(ff,prior['u_ff'],atol=1e-7)
                torch.manual_seed(args.seed)
                self.actor=DirectActor(94,256,ff)
                self.aopt=torch.optim.Adam([*self.actor.controller.parameters(),self.actor.log_std],lr=args.actor_lr)
            self.koopman_loaded=True
        else:
            # raw and BC never construct/read a Koopman model or MPC template.
            self.args=args;self.device=core.DEVICE;self.koopman=None;self.template={}
            self.koopman_loaded=False
            torch.manual_seed(args.seed)
            self.actor=DirectActor(62,436 if method=='BC-MLP' else 256,prior['u_ff'])
            self.critic=core.Critic(data.observation.mean(0),np.maximum(data.observation.std(0),.001),args.num_critics)
            self.target_critic=copy.deepcopy(self.critic).requires_grad_(False).eval()
            self.aopt=torch.optim.Adam([*self.actor.controller.parameters(),self.actor.log_std],lr=args.actor_lr)
            self.qopt=torch.optim.Adam(self.critic.parameters(),lr=args.critic_lr)
            self.log_alpha=nn.Parameter(torch.tensor(math.log(args.entropy_alpha),device=core.DEVICE))
            self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=args.temperature_lr)
            self.actor_updates=self.critic_updates=self.offline_actor_updates=self.online_actor_updates=0
            self.offline_critic_updates=self.online_critic_updates=self.critic_warmup_updates=0
        # Architecture construction must not change the shared critic initialization.
        torch.manual_seed(args.seed+61000)
        self.critic=core.Critic(data.observation.mean(0),np.maximum(data.observation.std(0),.001),args.num_critics)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False).eval()
        self.qopt=torch.optim.Adam(self.critic.parameters(),lr=args.critic_lr)
        torch.manual_seed(args.seed+62000)
        if method=='BC-MLP':self.actor.log_std.requires_grad_(False)
    def _encode(self,s):
        return self.koopman.lift(s) if self.koopman is not None else ((s-self.critic.center)/self.critic.scale).clamp(-10,10)
    def set_online_lr(self):
        for group in self.aopt.param_groups:group['lr']=self.args.online_actor_lr

"""PyTorch task adapters for pinned author implementations; see OFFICIAL_CONFIGS.md.

All baseline networks operate in the official normalized action coordinates.
No Koopman model, MPC solver, successful-trajectory BC stage, or BC regularizer.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

def init_linear(layer,method,final=False):
    with torch.no_grad():
        nn.init.zeros_(layer.bias)
        if method=='AWAC':
            bound=.001 if final else 1/math.sqrt(layer.weight.shape[0])
            nn.init.uniform_(layer.weight,-bound,bound)
            if final:nn.init.uniform_(layer.bias,-.001,.001)
        elif method=='RLPD':nn.init.xavier_uniform_(layer.weight)
        else:nn.init.orthogonal_(layer.weight,.01 if method=='Cal-QL' and final else math.sqrt(2))

def mlp(input_dim,hidden,output_dim,method,layer_norm=False):
    layers=[];d=input_dim
    for h in hidden:
        linear=nn.Linear(d,h);init_linear(linear,method);layers.append(linear)
        if layer_norm:layers.append(nn.LayerNorm(h,eps=1e-6))
        layers.append(nn.ReLU());d=h
    linear=nn.Linear(d,output_dim);init_linear(linear,method,True);layers.append(linear)
    return nn.Sequential(*layers)

class Policy(nn.Module):
    def __init__(self,method,u_ff):
        super().__init__();self.method=method
        self.register_buffer('u_ff',torch.as_tensor(u_ff,dtype=torch.float32))
        widths={'AWAC':[256]*4,'IQL':[256]*2,'Cal-QL':[512]*2,'RLPD':[256]*3}[method]
        self.net=mlp(62,widths,36 if method in ('Cal-QL','RLPD') else 18,method)
        if method=='RLPD':
            # Packed mean/std outputs are two independent official 18-d heads.
            # Xavier must use fan_out=18 for each, not the packed fan_out=36.
            nn.init.xavier_uniform_(self.net[-1].weight[:18])
            nn.init.xavier_uniform_(self.net[-1].weight[18:])
        if method in ('AWAC','IQL'):self.log_std_parameter=nn.Parameter(torch.zeros(18))
        if method=='Cal-QL':
            self.log_std_multiplier=nn.Parameter(torch.tensor(1.))
            self.log_std_offset=nn.Parameter(torch.tensor(-1.))
    def distribution_parameters(self,s):
        raw=self.net(s)
        if self.method in ('AWAC','IQL'):
            mean=(raw+torch.atanh((self.u_ff/.6).clamp(-.99999,.99999))).tanh()
            std=(-6+6*self.log_std_parameter.sigmoid()) if self.method=='AWAC' else self.log_std_parameter.clamp(-5,2)
        else:
            mean,std=raw.chunk(2,-1)
            mean=mean+torch.atanh((self.u_ff/.6).clamp(-.99999,.99999))
            if self.method=='Cal-QL':std=self.log_std_multiplier*std+self.log_std_offset
            std=std.clamp(-20,2)
        return mean,std.expand_as(mean)
    def sample(self,s,deterministic=False,k=1):
        mean,ls=self.distribution_parameters(s)
        if k!=1:mean=mean.unsqueeze(0).expand(k,*mean.shape);ls=ls.unsqueeze(0).expand_as(mean)
        eps=torch.zeros_like(mean) if deterministic else torch.randn_like(mean)
        z=mean+ls.exp()*eps
        logp=(-.5*(eps.square()+2*ls+math.log(2*math.pi))).sum(-1)
        if self.method in ('Cal-QL','RLPD'):
            logp-= (2*(math.log(2)-z-F.softplus(-2*z))).sum(-1)
            return z.tanh(),logp
        return z,logp
    def log_prob(self,s,a):
        mean,ls=self.distribution_parameters(s)
        if self.method in ('Cal-QL','RLPD'):
            z=torch.atanh(a.clamp(-.99999,.99999));correction=2*(math.log(2)-z-F.softplus(-2*z))
        else:z=a;correction=0.
        return (-.5*(((z-mean)/ls.exp()).square()+2*ls+math.log(2*math.pi))-correction).sum(-1)

class QEnsemble(nn.Module):
    def __init__(self,method):
        super().__init__();widths={'AWAC':[256]*2,'IQL':[256]*2,'Cal-QL':[512]*3,'RLPD':[256]*3}[method]
        self.heads=nn.ModuleList([mlp(80,widths,1,method,method=='RLPD') for _ in range(10 if method=='RLPD' else 2)])
    def forward(self,s,a):
        if a.ndim==3:s=s.unsqueeze(0).expand(a.shape[0],*s.shape)
        x=torch.cat((s,a),-1)
        return torch.stack([q(x).squeeze(-1) for q in self.heads])

def awac_weights(advantage,beta=2.):return torch.softmax(advantage/beta,dim=0)*len(advantage)
def iql_weights(advantage):return (advantage*3.).clamp(max=math.log(100.)).exp()
def expectile_loss(diff):return torch.where(diff>0,.7,.3)*diff.square()

class OfficialAgent:
    def __init__(self,method,u_ff,device='cuda'):
        self.method=method;self.device=torch.device(device)
        self.actor=Policy(method,u_ff).to(device);self.critic=QEnsemble(method).to(device)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False)
        self.aopt=torch.optim.Adam(self.actor.parameters(),lr=1e-4,weight_decay=1e-4 if method=='AWAC' else 0.)
        self.qopt=torch.optim.Adam(self.critic.parameters(),lr=1e-4)
        self.value=mlp(62,[256,256],1,'IQL').to(device) if method=='IQL' else None
        self.vopt=torch.optim.Adam(self.value.parameters(),lr=1e-4) if self.value is not None else None
        self.log_alpha=nn.Parameter(torch.tensor(0.,device=device))
        self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=1e-5)
        self.actor_updates=self.critic_updates=self.offline_actor_updates=self.online_actor_updates=0
        self.offline_critic_updates=self.online_critic_updates=0
    def set_online_lr(self):
        for group in self.aopt.param_groups:group['lr']=1e-6
    def action(self,s,p=None,deterministic=True):
        return .6*self.actor.sample(s,deterministic)[0].clamp(-1,1)
    def state_dict(self):
        return dict(method=self.method,**{k:getattr(self,k).state_dict() if getattr(self,k) is not None else None
            for k in ('actor','critic','target_critic','aopt','qopt','value','vopt','alpha_opt')},
            log_alpha=self.log_alpha.detach().clone(),**{k:getattr(self,k) for k in
            ('actor_updates','critic_updates','offline_actor_updates','online_actor_updates','offline_critic_updates','online_critic_updates')})
    def load_state_dict(self,state):
        assert state['method']==self.method
        for k,v in state.items():
            if k=='method':continue
            if k=='log_alpha':
                with torch.no_grad():self.log_alpha.copy_(v)
            elif k in ('actor','critic','target_critic','aopt','qopt','value','vopt','alpha_opt'):
                if v is not None:getattr(self,k).load_state_dict(v)
            else:setattr(self,k,v)
    def polyak(self):
        with torch.no_grad():
            for p,t in zip(self.critic.parameters(),self.target_critic.parameters(),strict=True):t.lerp_(p,.005)
    def critic_target(self,b):
        with torch.no_grad():
            if self.method=='IQL':v=self.value(b['ns']).squeeze(-1)
            else:
                a,_=self.actor.sample(b['ns'],k=10 if self.method=='Cal-QL' else 1)
                qs=self.target_critic(b['ns'],a)
                if self.method=='RLPD':v=qs[torch.randperm(10,device=self.device)[:2]].min(0).values
                elif self.method=='Cal-QL':v=qs.min(0).values.max(0).values
                else:v=qs.min(0).values
            return b['r']*.01+.99*b['discount']*v
    def calql_penalty(self,b,qd):
        with torch.no_grad():
            current,lp=self.actor.sample(b['s'],k=10);nxt,nlp=self.actor.sample(b['ns'],k=10)
            random=torch.empty_like(current).uniform_(-1,1)
        qr=self.critic(b['s'],random);qc=self.critic(b['s'],current);qn=self.critic(b['s'],nxt)
        lower=(b['mc']*.01).reshape(1,1,-1);valid=b['mc_valid'].reshape(1,1,-1)>.5
        qc=torch.where(valid,torch.maximum(qc,lower),qc);qn=torch.where(valid,torch.maximum(qn,lower),qn)
        # Official importance-sampled candidates exclude the dataset Q term.
        candidates=torch.cat((qr-18*math.log(.5),qn-nlp.unsqueeze(0),qc-lp.unsqueeze(0)),dim=1)
        return (torch.logsumexp(candidates,dim=1)-qd).mean(1).sum()
    def update(self,b,phase,actor_update=True):
        s=b['s'];a=(b['a']/.6)
        if self.method=='Cal-QL':a=a.clamp(-.99999,.99999)
        extra={}
        # Author IQL order: update V, update actor with target Q/new V, update Q.
        if self.method=='IQL':
            with torch.no_grad():qref=self.target_critic(s,a).min(0).values
            diff=qref-self.value(s).squeeze(-1);vloss=expectile_loss(diff).mean()
            self.vopt.zero_grad(set_to_none=True);vloss.backward();self.vopt.step()
            with torch.no_grad():adv=qref-self.value(s).squeeze(-1);weights=iql_weights(adv)
            aloss=-(weights*self.actor.log_prob(s,a)).mean()
            self.aopt.zero_grad(set_to_none=True);aloss.backward();self.aopt.step()
            extra.update(value_loss=float(vloss.detach()),actor_loss=float(aloss.detach()),weight_mean=float(weights.mean()))
        y=self.critic_target(b);qd=self.critic(s,a)
        td=(qd-y.unsqueeze(0)).square().mean(1)
        qloss=td.mean() if self.method=='RLPD' else td.sum()
        if self.method=='Cal-QL':
            penalty=self.calql_penalty(b,qd);qloss=qloss+penalty
            extra['calql_penalty']=float(penalty.detach())
        # AWAC and Cal-QL compute all gradients from the pre-update Q state.
        if self.method in ('AWAC','Cal-QL'):
            for p in self.critic.parameters():p.requires_grad_(False)
            if self.method=='AWAC':
                with torch.no_grad():
                    pi,_=self.actor.sample(s);adv=self.critic(s,a).min(0).values-self.critic(s,pi).min(0).values
                    weights=awac_weights(adv)
                aloss=-(weights*self.actor.log_prob(s,a)).mean()
                extra['weight_mean']=float(weights.mean())
            else:
                pi,logp=self.actor.sample(s)
                aloss=(self.log_alpha.exp().detach()*logp-self.critic(s,pi).min(0).values).mean()
            self.aopt.zero_grad(set_to_none=True);aloss.backward()
            for p in self.critic.parameters():p.requires_grad_(True)
            extra['actor_loss']=float(aloss.detach())
        self.qopt.zero_grad(set_to_none=True);qloss.backward()
        if not torch.isfinite(qloss):raise FloatingPointError('Nonfinite official critic loss')
        self.qopt.step();self.polyak()
        if self.method in ('AWAC','Cal-QL'):self.aopt.step()
        if self.method=='RLPD' and actor_update:
            for p in self.critic.parameters():p.requires_grad_(False)
            pi,logp=self.actor.sample(s)
            aloss=(self.log_alpha.exp().detach()*logp-self.critic(s,pi).mean(0)).mean()
            self.aopt.zero_grad(set_to_none=True);aloss.backward();self.aopt.step()
            for p in self.critic.parameters():p.requires_grad_(True)
            extra['actor_loss']=float(aloss.detach())
        if self.method=='Cal-QL' or (self.method=='RLPD' and actor_update):
            alpha_loss=-(self.log_alpha*(logp.detach()-18)).mean() if self.method=='Cal-QL' else self.log_alpha.exp()*(-logp.detach().mean()+9)
            self.alpha_opt.zero_grad(set_to_none=True);alpha_loss.backward();self.alpha_opt.step()
            extra['alpha']=float(self.log_alpha.exp().detach())
        self.critic_updates+=1
        if phase=='offline':self.offline_critic_updates+=1
        else:self.online_critic_updates+=1
        did_actor=self.method!='RLPD' or actor_update
        if did_actor:
            self.actor_updates+=1
            if phase=='offline':self.offline_actor_updates+=1
            else:self.online_actor_updates+=1
        return dict(critic_loss=float(qloss.detach()),td_loss=float(td.mean().detach()),
            actor_updated=did_actor,actor_updates=self.actor_updates,critic_updates=self.critic_updates,**extra)

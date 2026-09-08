"""Version20: staged CalQL+BC offline and ensemble RL online.

Independent versioned runner: gradient-capped BC, max-Q backup, and an
explicit matched-budget comparison of TD versus behavior-return critic warmup.
No online expert queries or action substitution are used.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROJECT=Path(os.environ.get('MANISOFT_PUSH_PROJECT','/root/autodl-tmp/AC-MPC/manisoft_wall_bypass_sac/AC-MPC'))
sys.path.insert(0,str(PROJECT/'scripts'))
import train_obstacle_kmpc_supervised as baseline
import formal_reward_v9 as reward_definition
from previous_action_push_kmpc_actor import enable_previous_action

ROOT=baseline.ROOT
DATA=ROOT/'offline_buffers/manisoft_push_real_200k_proximity_reward04_contact10_scale50_stepneg04_objprog1000_failneg10_v1.npz'
DEVICE=torch.device('cuda')
REWARD_VERSION='legacy'

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def emit(path,row):
    with path.open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)

def reward_fn(s,ns,success,failure):
    """Same transition-only definition for the offline and online phases."""
    if REWARD_VERSION!='legacy':return reward_definition.reward(s,ns,success,failure,REWARD_VERSION)
    old_goal=np.linalg.norm(s[...,54:56]-s[...,51:53],axis=-1)
    new_goal=np.linalg.norm(ns[...,54:56]-ns[...,51:53],axis=-1)
    old_tip=np.linalg.norm(s[...,30:33]-s[...,54:57],axis=-1)
    new_tip=np.linalg.norm(ns[...,30:33]-ns[...,54:57],axis=-1)
    contact=(ns[...,61]>.5)&(s[...,61]<.5)
    return (-.02+20*(old_tip-new_tip)*(s[...,61]<.5)
            +1000*(old_goal-new_goal)+10*contact
            +100*np.asarray(success)-10*np.asarray(failure)).astype(np.float32)

BaseEnvironment=baseline.online.ManiSoftKinematicPushEnv
class RewardAlignedEnvironment(BaseEnvironment):
    """The same transition reward is returned by the evaluated environment."""
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        self.reward_state,self.reward_object=baseline.online.task_state(obs,self,None)
        return obs,info
    def step(self,action):
        obs,original,terminated,truncated,info=super().step(action)
        _,ground=baseline.online.minimum_clearance(self)
        failure=bool(info.get('collision',False) or info.get('table_collision',False) or ground)
        info['ground_violation']=bool(ground or info.get('table_collision',False))
        info['task_failure']=failure
        terminated=bool(terminated or failure)
        ns,obj=baseline.online.task_state(obs,self,self.reward_object)
        reward=float(reward_fn(self.reward_state,ns,bool(info.get('is_success',False)),failure))
        self.reward_state,self.reward_object=ns,obj
        info['original_environment_reward']=original
        return obs,reward,terminated,truncated,info

class Critic(nn.Module):
    def __init__(self,center,scale,num_critics=2):
        super().__init__()
        self.register_buffer('center',torch.as_tensor(center,device=DEVICE))
        self.register_buffer('scale',torch.as_tensor(scale,device=DEVICE))
        def head(): return nn.Sequential(nn.Linear(98,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,1))
        self.heads=nn.ModuleList([head().to(DEVICE) for _ in range(num_critics)])
    def forward(self,s,p,a):
        x=torch.cat((((s-self.center)/self.scale).clamp(-10,10),p/.6,a/.6),-1)
        return torch.stack([head(x).squeeze(-1) for head in self.heads])

class MLPActor(nn.Module):
    """Physical tanh Gaussian actor, same noise/density convention as KMPC."""
    def __init__(self,args):
        super().__init__()
        self.with_history=not args.no_history
        self.controller=nn.Sequential(nn.Linear(80 if self.with_history else 62,436),nn.GELU(),nn.Linear(436,436),nn.GELU(),nn.Linear(436,18)).to(DEVICE)
        nn.init.zeros_(self.controller[-1].weight);nn.init.zeros_(self.controller[-1].bias)
        self.log_std=nn.Parameter(torch.full((18,),args.log_std_init,device=DEVICE))
        self.log_std_min=-6.;self.log_std_max=args.log_std_max
    def sample(self,features,deterministic=False,previous_action=None,samples=1,**kwargs):
        location=self.controller(torch.cat((features,previous_action/.6),-1) if self.with_history else features)
        if samples!=1:location=location.unsqueeze(0).expand(samples,*location.shape)
        log_std=self.log_std.clamp(self.log_std_min,self.log_std_max).expand_as(location)
        noise=torch.zeros_like(location) if deterministic else torch.randn_like(location)
        pre=location+log_std.exp()*noise
        action=.6*torch.tanh(pre)
        normal=-.5*(noise.square()+2*log_std+math.log(2*math.pi))
        correction=2*(math.log(2)-pre-F.softplus(-2*pre))
        logp=(normal-correction-math.log(.6)).sum(-1)
        return action,logp,None

class CoreAgent:
    def __init__(self,args,data):
        self.args=args
        if args.normalization_dataset:
            data=baseline.online.ManiSoftPushOfflineDataset(args.normalization_dataset,gamma=args.gamma,behavior_clone_success_only=True)
        template=torch.load(baseline.SOURCE,map_location='cpu',weights_only=False)
        _,self.koopman,legacy=baseline.online.build_learner(
            template['method'],Path(template['koopman']['path']),data,
            seed=args.seed,device='cuda',updates=args.offline_updates,batch_size=args.batch_size,
            horizon=5,solver_iterations=5,discount=args.gamma,ff_centered=True,
            u_ff=np.asarray(template['u_ff'],np.float32),
            state_center_correction_scale=.3,action_center_correction_scale=.3)
        self.actor=legacy.actor
        if not args.no_history: enable_previous_action(self.actor)
        torch.manual_seed(args.seed)
        for layer in self.actor.controller:
            if isinstance(layer,nn.Linear): layer.reset_parameters()
        nn.init.zeros_(self.actor.controller[-1].weight)
        nn.init.zeros_(self.actor.controller[-1].bias)
        self.actor.log_std.requires_grad_(True)
        self.actor.log_std_min=-6.
        self.actor.log_std_max=args.log_std_max
        with torch.no_grad(): self.actor.log_std.fill_(args.log_std_init)
        self.actor.set_max_action_delta(None)
        if args.actor_init:
            init=torch.load(args.actor_init,map_location=DEVICE,weights_only=False)
            self.actor.load_state_dict(init['learner']['actor'])
            with torch.no_grad(): self.actor.log_std.fill_(args.log_std_init)
        if args.architecture=='mlp':
            torch.manual_seed(args.seed)
            self.actor=MLPActor(args)
        center=data.observation.mean(0)
        scale=np.maximum(data.observation.std(0),.001)
        self.critic=Critic(center,scale,args.num_critics)
        self.target_critic=copy.deepcopy(self.critic).eval()
        for p in self.target_critic.parameters(): p.requires_grad_(False)
        self.aopt=torch.optim.Adam([*self.actor.controller.parameters(),self.actor.log_std],lr=args.actor_lr)
        self.qopt=torch.optim.Adam(self.critic.parameters(),lr=args.critic_lr)
        self.log_alpha=nn.Parameter(torch.tensor(math.log(args.entropy_alpha),device=DEVICE))
        self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=args.temperature_lr)
        self.critic_updates=0; self.actor_updates=0
        self.offline_actor_updates=0; self.online_actor_updates=0
        self.offline_critic_updates=0; self.online_critic_updates=0
        self.critic_warmup_updates=0
        self.device=DEVICE
        self.template=template
    def _encode(self,s):
        if self.args.architecture=='mlp':return ((s-self.critic.center)/self.critic.scale).clamp(-10,10)
        return self.koopman.lift(s)
    def action(self,s,p,deterministic=True):
        return self.actor.sample(self._encode(s),deterministic=deterministic,previous_action=p)[0]
    def calibrated_penalty(self,b,qdata):
        n=len(b['s']); k=self.args.cql_actions
        with torch.no_grad():
            ca,clp,_=self.actor.sample(self._encode(b['s']),previous_action=b['p'],samples=k)
            na,nlp,_=self.actor.sample(self._encode(b['ns']),previous_action=b['a'],samples=k)
            if k==1: ca=ca.unsqueeze(0);clp=clp.unsqueeze(0);na=na.unsqueeze(0);nlp=nlp.unsqueeze(0)
            ra=torch.empty_like(ca).uniform_(-.6,.6)
        ss=b['s'].unsqueeze(0).expand(k,-1,-1).reshape(k*n,-1)
        pp=b['p'].unsqueeze(0).expand(k,-1,-1).reshape(k*n,-1)
        def q(actions): return torch.stack(self.critic(ss,pp,actions.reshape(k*n,18))).reshape(2,k,n)
        qr,qc,qn=q(ra),q(ca),q(na)
        lower=(b['mc']*self.args.reward_scale).reshape(1,1,n)
        valid=b['mc_valid'].reshape(1,1,n)>.5
        rate=(((qc<lower).float()+(qn<lower).float())*.5*valid).sum()/(valid.sum()*2*k).clamp_min(1)
        qc=torch.where(valid,torch.maximum(qc,lower),qc)
        qn=torch.where(valid,torch.maximum(qn,lower),qn)
        random_log_density=-18*math.log(1.2)
        if self.args.cql_importance_sample:
            values=torch.cat((qr-random_log_density,qc-clp.unsqueeze(0),qn-nlp.unsqueeze(0)),dim=1)
        else:
            # Official Cal-QL cql_importance_sample=False branch, including Q_data.
            # Avoids the narrow 18-D policy's large log density dominating the
            # finite-sample partition estimate. MC clamps are still active.
            values=torch.cat((qr,torch.stack(qdata).unsqueeze(1),qc,qn),dim=1)
        penalty=(torch.logsumexp(values,dim=1)-torch.stack(qdata)).mean(dim=1).sum()
        return penalty,dict(cql_penalty=float(penalty.detach()),calibration_bound_rate=float(rate.detach()),calibration_valid_fraction=float(b['mc_valid'].mean()),random_action_log_density=random_log_density)
    def bellman_target(self,b):
        with torch.no_grad():
            k=self.args.max_backup_actions
            actions,logp,_=self.actor.sample(self._encode(b['ns']),previous_action=b['a'],samples=k)
            if k==1:
                target_q=torch.minimum(*self.target_critic(b['ns'],b['a'],actions))
                target_logp=logp
            else:
                n=len(b['ns'])
                states=b['ns'].unsqueeze(0).expand(k,-1,-1).reshape(k*n,-1)
                prev=b['a'].unsqueeze(0).expand(k,-1,-1).reshape(k*n,-1)
                values=torch.minimum(*self.target_critic(states,prev,actions.reshape(k*n,-1))).reshape(k,n)
                target_q,indices=values.max(dim=0)
                target_logp=logp.gather(0,indices.unsqueeze(0)).squeeze(0)
            if self.args.backup_entropy:target_q=target_q-self.log_alpha.exp().detach()*target_logp
            return b['r']*self.args.reward_scale+self.args.gamma*b['discount']*target_q
    def warmup_critic(self,b):
        if self.args.critic_warmup_mode=='mc':
            if not torch.all(b['mc_valid']>.5):raise ValueError('MC initialization requires complete recorded returns')
            target=b['mc']*self.args.reward_scale
        else:target=self.bellman_target(b)
        q1,q2=self.critic(b['s'],b['p'],b['a'])
        regression=F.mse_loss(q1,target)+F.mse_loss(q2,target)
        penalty,metrics=self.calibrated_penalty(b,(q1,q2))
        loss=regression+self.args.cql_weight*penalty
        self.qopt.zero_grad(set_to_none=True);loss.backward()
        grad=nn.utils.clip_grad_norm_(self.critic.parameters(),10.)
        if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError('Critic warmup nonfinite')
        self.qopt.step()
        with torch.no_grad():
            for tp,p in zip(self.target_critic.parameters(),self.critic.parameters(),strict=True):tp.lerp_(p,self.args.tau)
        self.critic_warmup_updates+=1;self.critic_updates+=1;self.offline_critic_updates+=1
        return dict(warmup_mode=self.args.critic_warmup_mode,regression_loss=float(regression.detach()),
                    q_mean=float((q1.mean()+q2.mean()).detach()/2),target_mean=float(target.mean()),
                    critic_grad_norm=float(grad),critic_warmup_updates=self.critic_warmup_updates,
                    actor_updates=self.actor_updates,critic_updates=self.critic_updates,**metrics)
    def update(self,b,bc,phase,diagnose=False):
        a=self.args
        if a.algorithm=='bc':
            if phase!='offline':raise ValueError('BC baseline has no online learning')
            prediction=self.action(bc['s'],bc['p'])
            mse=((prediction-bc['a'])/.6).square().mean();loss=a.bc_weight*mse
            self.aopt.zero_grad(set_to_none=True);loss.backward()
            grad=nn.utils.clip_grad_norm_(self.actor.controller.parameters(),10.)
            if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError('BC nonfinite')
            self.aopt.step();self.actor_updates+=1;self.offline_actor_updates+=1
            return dict(actor_bc_loss=float(mse.detach()),bc_weighted_loss=float(loss.detach()),actor_grad_norm=float(grad),
                actor_updates=self.actor_updates,offline_actor_updates=self.offline_actor_updates,
                critic_updates=self.critic_updates,online_actor_updates=0)
        y=self.bellman_target(b)
        q1,q2=self.critic(b['s'],b['p'],b['a'])
        bellman=F.mse_loss(q1,y)+F.mse_loss(q2,y)
        penalty,cql_metrics=self.calibrated_penalty(b,(q1,q2))
        cql_weight=a.cql_weight if phase=='offline' else a.online_cql_weight
        loss=bellman+cql_weight*penalty
        self.qopt.zero_grad(set_to_none=True); loss.backward()
        qgrad=nn.utils.clip_grad_norm_(self.critic.parameters(),10.)
        if not torch.isfinite(loss) or not torch.isfinite(qgrad): raise FloatingPointError('critic nonfinite')
        self.qopt.step()
        self.critic_updates+=1
        if phase=='offline': self.offline_critic_updates+=1
        else: self.online_critic_updates+=1
        m=dict(bellman_loss=float(bellman.detach()),cql_weight=cql_weight,critic_grad_norm=float(qgrad),q_mean=float((q1.mean()+q2.mean()).detach()/2),target_q_mean=float(y.mean()),actor_updated=False,online_batch_fraction=float((1-b['offline']).mean()),**cql_metrics)
        if self.critic_updates%a.policy_delay==0:
            for p in self.critic.parameters(): p.requires_grad_(False)
            pi,logp,_=self.actor.sample(self._encode(b['s']),previous_action=b['p'])
            pq1,pq2=self.critic(b['s'],b['p'],pi)
            qpi=torch.minimum(pq1,pq2)
            q_objective=-qpi.mean()
            entropy_term=self.log_alpha.exp().detach()*logp.mean()
            rl=q_objective+entropy_term
            bc_pi=self.action(bc['s'],bc['p'])
            bc_loss=((bc_pi-bc['a'])/.6).square().mean()
            bc_weight=a.online_bc_weight if phase=='online' and a.online_bc_weight is not None else a.bc_weight
            parameters=list(self.actor.controller.parameters())
            cap_metrics={}
            if a.bc_gradient_cap is not None:
                gq=torch.autograd.grad(q_objective,parameters,retain_graph=True)
                gb_raw=torch.autograd.grad(bc_loss,parameters,retain_graph=True)
                nq=torch.stack([g.square().sum() for g in gq]).sum().sqrt().detach()
                nb=torch.stack([g.square().sum() for g in gb_raw]).sum().sqrt().detach()
                bc_weight=min(bc_weight,float(a.bc_gradient_cap*nq/(nb+1e-12)))
                cap_metrics=dict(q_gradient_norm_for_cap=float(nq),raw_bc_gradient_norm=float(nb),
                                 weighted_bc_to_q_gradient_ratio=float(bc_weight*nb/(nq+1e-12)),
                                 bc_gradient_cap=a.bc_gradient_cap)
            bc_term=bc_weight*bc_loss
            actor_loss=rl+bc_term
            metrics={}
            if diagnose:
                gr=torch.autograd.grad(rl,parameters,retain_graph=True)
                gb=torch.autograd.grad(bc_term,parameters,retain_graph=True)
                vr=torch.cat([g.reshape(-1) for g in gr]); vb=torch.cat([g.reshape(-1) for g in gb])
                nr=vr.norm(); nb=vb.norm()
                metrics=dict(rl_gradient_norm=float(nr),bc_gradient_norm=float(nb),rl_to_bc_gradient_ratio=float(nr/(nb+1e-12)),rl_bc_gradient_cosine=float(torch.dot(vr,vb)/(nr*nb+1e-12)))
            self.aopt.zero_grad(set_to_none=True); actor_loss.backward()
            agrad=nn.utils.clip_grad_norm_(parameters,10.)
            if not torch.isfinite(actor_loss) or not torch.isfinite(agrad): raise FloatingPointError('actor nonfinite')
            self.aopt.step()
            alpha_loss=-(self.log_alpha*(logp.detach()+a.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True); alpha_loss.backward(); self.alpha_opt.step()
            for p in self.critic.parameters(): p.requires_grad_(True)
            with torch.no_grad():
                for tp,p in zip(self.target_critic.parameters(),self.critic.parameters(),strict=True): tp.lerp_(p,a.tau)
            self.actor_updates+=1
            if phase=='offline': self.offline_actor_updates+=1
            else: self.online_actor_updates+=1
            m.update(actor_updated=True,actor_rl_loss=float(rl.detach()),actor_q_loss=float(q_objective.detach()),actor_entropy_term=float(entropy_term.detach()),actor_bc_loss=float(bc_loss.detach()),bc_weighted_loss=float(bc_term.detach()),effective_bc_weight=bc_weight,actor_grad_norm=float(agrad),entropy_alpha=float(self.log_alpha.exp().detach()),policy_entropy=float(-logp.detach().mean()),**metrics,**cap_metrics)
        return dict(m,critic_updates=self.critic_updates,actor_updates=self.actor_updates,offline_actor_updates=self.offline_actor_updates,online_actor_updates=self.online_actor_updates)
    def state_dict(self):
        return {k:getattr(self,k).state_dict() for k in ('actor','critic','target_critic','aopt','qopt','alpha_opt')}|{k:getattr(self,k) for k in ('actor_updates','critic_updates','offline_actor_updates','online_actor_updates','offline_critic_updates','online_critic_updates','critic_warmup_updates')}|{'log_alpha':self.log_alpha.detach().clone()}
    def load_state_dict(self,state):
        for k,v in state.items():
            if k=='log_alpha':
                with torch.no_grad(): self.log_alpha.copy_(v)
            elif k in ('actor','critic','target_critic','aopt','qopt','alpha_opt'): getattr(self,k).load_state_dict(v)
            else: setattr(self,k,v)

class Agent(CoreAgent):
    """Staged CalQL offline, ensemble online, one actor step per real interaction."""
    def bellman_target(self,b):
        with torch.no_grad():
            action,_,_=self.actor.sample(self._encode(b['ns']),previous_action=b['a'])
            qs=self.target_critic(b['ns'],b['a'],action)
            ids=torch.randperm(self.args.num_critics,device=DEVICE)[:2]
            value=qs[ids].min(0).values
            return b['r']*self.args.reward_scale+self.args.gamma*b['discount']*value

    def calibrated_penalty(self,b,qdata):
        n=len(b['s']);k=self.args.cql_actions;e=self.args.num_critics
        with torch.no_grad():
            ca,_,_=self.actor.sample(self._encode(b['s']),previous_action=b['p'],samples=k)
            na,_,_=self.actor.sample(self._encode(b['ns']),previous_action=b['a'],samples=k)
            if k==1:ca=ca.unsqueeze(0);na=na.unsqueeze(0)
            ra=torch.empty_like(ca).uniform_(-.6,.6)
        ss=b['s'].unsqueeze(0).expand(k,-1,-1).reshape(k*n,-1)
        pp=b['p'].unsqueeze(0).expand(k,-1,-1).reshape(k*n,-1)
        def q(a):return self.critic(ss,pp,a.reshape(k*n,18)).reshape(e,k,n)
        qr,qc,qn=q(ra),q(ca),q(na)
        lower=(b['mc']*self.args.reward_scale).reshape(1,1,n)
        valid=b['mc_valid'].reshape(1,1,n)>.5
        rate=(((qc<lower).float()+(qn<lower).float())*.5*valid).sum()/(valid.sum()*e*k).clamp_min(1)
        qc=torch.where(valid,torch.maximum(qc,lower),qc)
        qn=torch.where(valid,torch.maximum(qn,lower),qn)
        values=torch.cat((qr,qdata.unsqueeze(1),qc,qn),1)
        penalty=(torch.logsumexp(values,1)-qdata).mean()
        return penalty,dict(cql_penalty=float(penalty.detach()),calibration_bound_rate=float(rate.detach()))

    def critic_step(self,b,phase):
        y=self.bellman_target(b)
        qs=self.critic(b['s'],b['p'],b['a'])
        td=(qs-y.unsqueeze(0)).square().mean()
        weight=self.args.cql_weight if phase=='offline' else self.args.online_cql_weight
        penalty,extra=self.calibrated_penalty(b,qs) if weight else (torch.zeros_like(td),{})
        loss=td+weight*penalty
        self.qopt.zero_grad(set_to_none=True);loss.backward()
        grad=nn.utils.clip_grad_norm_(self.critic.parameters(),10.)
        if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError('v20 critic nonfinite')
        self.qopt.step()
        with torch.no_grad():
            for tp,p in zip(self.target_critic.parameters(),self.critic.parameters(),strict=True):tp.lerp_(p,self.args.tau)
        self.critic_updates+=1
        if phase=='offline':self.offline_critic_updates+=1
        else:self.online_critic_updates+=1
        return dict(bellman_loss=float(td.detach()),critic_loss=float(loss.detach()),
            critic_grad_norm=float(grad),cql_weight=weight,q_mean=float(qs.detach().mean()),
            q_ensemble_std=float(qs.detach().std(0,unbiased=False).mean()),target_q_mean=float(y.mean()),**extra)

    def warmup_critic(self,b):
        m=self.critic_step(b,'offline');self.critic_warmup_updates+=1
        return dict(m,actor_updates=self.actor_updates,critic_updates=self.critic_updates)

    def bc_coefficient(self,phase):
        if phase=='offline':return self.args.bc_weight
        fraction=min(1.,self.online_actor_updates/max(1,self.args.bc_decay_steps-1))
        return self.args.online_bc_weight+(self.args.online_bc_final-self.args.online_bc_weight)*fraction

    def update(self,b,bc,phase,diagnose=False,actor_update=True):
        if self.args.algorithm=='bc':return super().update(b,bc,phase,diagnose)
        m=self.critic_step(b,phase)
        m['actor_updated']=False
        if actor_update:
            n=min(32,len(b['s']),len(bc['s']))
            if diagnose:
                states=torch.cat((b['s'][:n],bc['s'][:n]));prev=torch.cat((b['p'][:n],bc['p'][:n]))
                with torch.no_grad():before=self.action(states,prev).clone()
            anchor=phase=='offline' and self.offline_actor_updates<self.args.bc_anchor_updates
            if anchor:
                original=self.args.algorithm
                self.args.algorithm='bc'
                self.actor.log_std.requires_grad_(False);self.actor.log_std.grad=None
                try:am=super().update(b,bc,phase,diagnose=False)
                finally:
                    self.args.algorithm=original
                    self.actor.log_std.requires_grad_(True)
                m.update(am,actor_updated=True,actor_stage='BC_anchor',effective_bc_weight=self.args.bc_weight,
                    actor_rl_loss=0.,actor_q_loss=0.,actor_entropy_term=0.)
            else:
                for p in self.critic.parameters():p.requires_grad_(False)
                pi,logp,_=self.actor.sample(self._encode(b['s']),previous_action=b['p'])
                q_objective=-self.critic(b['s'],b['p'],pi).mean()
                entropy=self.log_alpha.exp().detach()*logp.mean()
                rl=q_objective+entropy
                mse=((self.action(bc['s'],bc['p'])-bc['a'])/.6).square().mean()
                weight=self.bc_coefficient(phase);term=weight*mse
                loss=rl+term
                parameters=list(self.actor.controller.parameters())
                extra={}
                if diagnose:
                    vr=torch.cat([g.reshape(-1) for g in torch.autograd.grad(rl,parameters,retain_graph=True)])
                    vb=torch.cat([g.reshape(-1) for g in torch.autograd.grad(term,parameters,retain_graph=True)])
                    nr=vr.norm();nb=vb.norm()
                    extra=dict(rl_gradient_norm=float(nr),bc_gradient_norm=float(nb),
                        rl_to_bc_gradient_ratio=float(nr/(nb+1e-12)),rl_bc_gradient_cosine=float(torch.dot(vr,vb)/(nr*nb+1e-12)))
                self.aopt.zero_grad(set_to_none=True);loss.backward()
                grad=nn.utils.clip_grad_norm_(parameters,10.)
                if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError('v20 actor nonfinite')
                self.aopt.step()
                alpha_loss=-(self.log_alpha*(logp.detach()+self.args.target_entropy)).mean()
                self.alpha_opt.zero_grad(set_to_none=True);alpha_loss.backward();self.alpha_opt.step()
                for p in self.critic.parameters():p.requires_grad_(True)
                self.actor_updates+=1
                if phase=='offline':self.offline_actor_updates+=1
                else:self.online_actor_updates+=1
                m.update(actor_updated=True,actor_stage='RL_BC',actor_rl_loss=float(rl.detach()),
                    actor_q_loss=float(q_objective.detach()),actor_entropy_term=float(entropy.detach()),
                    actor_bc_loss=float(mse.detach()),bc_weighted_loss=float(term.detach()),effective_bc_weight=weight,
                    actor_grad_norm=float(grad),entropy_alpha=float(self.log_alpha.exp().detach()),**extra)
            if diagnose:
                with torch.no_grad():
                    delta=self.action(states,prev)-before
                    m.update(action_update_rms_mixed_states=float(delta[:n].square().mean().sqrt()),
                        action_update_rms_success_states=float(delta[n:].square().mean().sqrt()))
        return dict(m,critic_updates=self.critic_updates,actor_updates=self.actor_updates,
            offline_actor_updates=self.offline_actor_updates,online_actor_updates=self.online_actor_updates,
            offline_critic_updates=self.offline_critic_updates,online_critic_updates=self.online_critic_updates,
            online_batch_fraction=float((1-b['offline']).mean()),num_critics=self.args.num_critics)


class Dataset:
    def __init__(self,args):
        global REWARD_VERSION
        REWARD_VERSION=args.reward_version
        if args.bc_labels_dir:raise ValueError('Formal experiments forbid extra correction labels')
        self.data=baseline.online.ManiSoftPushOfflineDataset(args.dataset,gamma=args.gamma,behavior_clone_success_only=True)
        d=self.data
        with np.load(args.dataset) as f:
            success=f['success'].astype(bool)
            failure=f['task_failure'].astype(bool) if 'task_failure' in f else f['collision'].astype(bool)|f['ground_violation'].astype(bool)
            eligible=f['bc_eligible'].astype(bool) if 'bc_eligible' in f else np.ones(len(d),bool)
        r=reward_fn(d.observation,d.next_observation,success,failure)
        mc=np.empty(len(d),np.float32); running=0.
        for i in range(len(d)-1,-1,-1):
            running=float(r[i])+args.gamma*float(d.discount[i])*running
            mc[i]=running
        self.arrays=dict(s=d.observation,ns=d.next_observation,a=d.action,p=d.previous_action,r=r,discount=d.discount,mc=mc,mc_valid=np.ones(len(d),np.float32),offline=np.ones(len(d),np.float32))
        self.rows={k:torch.as_tensor(v,device=DEVICE) for k,v in self.arrays.items()}
        self.success=np.flatnonzero((d.behavior_clone_mask>.5)&eligible)
        if not len(self.success):raise ValueError('No original eligible BC successes')
        starts=np.r_[0,np.flatnonzero(np.diff(d.episode_id))+1]
        episode_step=np.arange(len(d))-np.repeat(starts,np.diff(np.r_[starts,len(d)]))
        self.early_success=self.success[episode_step[self.success]<50]
        self.rng=np.random.default_rng(args.seed)
        self.bc_rng=np.random.default_rng(args.seed+18001)
        self.args=args
        self.bc_extra=None;self.bc_extra_manifest=[]
        if args.bc_labels_dir:
            labels=[]
            for folder in args.bc_labels_dir:
                for path in sorted([*folder.glob('episode_*.npz'),*folder.glob('collection_*.npz')]):
                    with np.load(path,allow_pickle=False) as archive:
                        obs=archive['observation'].astype(np.float32)
                        previous=archive['previous_action'].astype(np.float32)
                        if 'expert_action' in archive:
                            action=archive['expert_action'].astype(np.float32)
                        else:
                            result=json.loads(str(archive['result']))
                            metadata=json.loads((folder/'args.json').read_text())
                            if not result.get('expert') or metadata.get('mode')!='expert':
                                raise ValueError(f'Missing expert labels in nonexpert rollout: {path}')
                            action=archive['action'].astype(np.float32)
                    if obs.shape!=(len(obs),62) or action.shape!=(len(obs),18) or previous.shape!=action.shape:
                        raise ValueError(f'Invalid offline BC labels: {path}')
                    if not all(np.isfinite(x).all() for x in (obs,action,previous)) or np.abs(action).max()>.600001:
                        raise ValueError(f'Nonfinite or out-of-bounds BC labels: {path}')
                    labels.append(dict(s=obs,p=previous,a=action))
                    self.bc_extra_manifest.append(dict(path=str(path),sha256=digest(path),rows=len(obs),
                        role='offline_actor_regularization_only_not_Bellman_actions'))
            if not labels:raise ValueError('No saved expert labels found')
            self.bc_extra={k:torch.as_tensor(np.concatenate([row[k] for row in labels]),device=DEVICE) for k in ('s','p','a')}
    def sample(self,n,success=False):
        if success:
            extra=int(n*self.args.bc_extra_fraction) if self.bc_extra is not None else 0
            n-=extra
            early=int(n*self.args.bc_early_fraction)
            idx=np.r_[self.bc_rng.choice(self.success,n-early),self.bc_rng.choice(self.early_success,early)]
            batch={k:self.rows[k][idx] for k in ('s','p','a')}
            if extra:
                ids=self.bc_rng.integers(len(self.bc_extra['s']),size=extra)
                batch={k:torch.cat((value,self.bc_extra[k][ids])) for k,value in batch.items()}
            return batch
        else:
            idx=self.rng.integers(len(self.data),size=n)
        return {k:v[idx] for k,v in self.rows.items()}

def evaluate(agent,args,output,phase,step,seeds=None):
    seeds=list(range(args.eval_seed,args.eval_seed+args.eval_episodes)) if seeds is None else seeds
    rows=[]
    baseline.online.ManiSoftKinematicPushEnv=RewardAlignedEnvironment
    try:
        for seed in seeds:
            row=baseline.rollout(agent,args,seed,args.jitter_mm/1000,save=output/f'{phase}_{step:06d}_seed{seed}.npz')
            rows.append(row)
    finally: baseline.online.ManiSoftKinematicPushEnv=BaseEnvironment
    result=dict(phase=phase,step=step,success_rate=float(np.mean([r['success'] for r in rows])),episodes=rows,critic_updates=agent.critic_updates,actor_updates=agent.actor_updates,online_actor_updates=agent.online_actor_updates)
    emit(output/'evaluations.jsonl',result)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--architecture',choices=['mlp','kmpc'],default='kmpc')
    p.add_argument('--algorithm',choices=['bc','calql_bc'],default='calql_bc')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--num-critics',type=int,default=10)
    p.add_argument('--bc-anchor-updates',type=int,default=3000)
    p.add_argument('--online-bc-final',type=float,default=300.)
    p.add_argument('--bc-decay-steps',type=int,default=12000)
    p.add_argument('--bc-gradient-cap',type=float)
    p.add_argument('--max-backup-actions',type=int,default=1)
    p.add_argument('--critic-warmup-mode',choices=['td','mc'],default='td')
    p.add_argument('--critic-warmup-updates',type=int,default=0)
    p.add_argument('--reward-version',choices=['legacy','failure100','route'],default='legacy')
    p.add_argument('--normalization-dataset',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=DATA)
    p.add_argument('--offline-updates',type=int,default=20000)
    p.add_argument('--online-steps',type=int,default=10000)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--actor-lr',type=float,default=1e-4)
    p.add_argument('--online-actor-lr',type=float,default=1e-5)
    p.add_argument('--critic-lr',type=float,default=1e-4)
    p.add_argument('--bc-weight',type=float,default=1000.)
    p.add_argument('--online-bc-weight',type=float)
    p.add_argument('--bc-early-fraction',type=float,default=.25)
    p.add_argument('--no-history',action='store_true')
    p.add_argument('--bc-labels-dir',type=Path,action='append')
    p.add_argument('--bc-extra-fraction',type=float,default=.5)
    p.add_argument('--gamma',type=float,default=.999)
    p.add_argument('--tau',type=float,default=.005)
    p.add_argument('--policy-delay',type=int,default=1)
    p.add_argument('--exploration-noise',type=float,default=0.)
    p.add_argument('--reward-scale',type=float,default=.01)
    p.add_argument('--cql-weight',type=float,default=.01)
    p.add_argument('--online-cql-weight',type=float,default=.01)
    p.add_argument('--cql-actions',type=int,default=5)
    p.add_argument('--cql-importance-sample',action='store_true')
    p.add_argument('--entropy-alpha',type=float,default=.0001)
    p.add_argument('--temperature-lr',type=float,default=1e-5)
    p.add_argument('--target-entropy',type=float,default=-70.)
    p.add_argument('--log-std-init',type=float,default=-5.)
    p.add_argument('--log-std-max',type=float,default=-4.)
    p.add_argument('--backup-entropy',action='store_true')
    p.add_argument('--utd',type=int,default=1)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--eval-seed',type=int,default=701)
    p.add_argument('--eval-episodes',type=int,default=2)
    p.add_argument('--eval-interval',type=int,default=5000)
    p.add_argument('--online-eval-interval',type=int,default=2000)
    p.add_argument('--jitter-mm',type=float,default=3.)
    p.add_argument('--table-collision-z',type=float,default=0.)
    p.add_argument('--actor-init',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--no-eval',action='store_true')
    args=p.parse_args()
    # Inherit configuration on continuation; only explicitly supplied options
    # override saved training values. Evaluation controls remain caller-owned.
    if args.resume:
        resume_meta=torch.load(args.resume,map_location='cpu',weights_only=False)
        provided={action.dest for action in p._actions if any(
            token==option or token.startswith(option+'=')
            for token in sys.argv[1:] for option in action.option_strings)}
        runtime={'output','resume','evaluate_only','no_eval'}
        for key,value in resume_meta['args'].items():
            if key not in provided|runtime: setattr(args,key,value)
        del resume_meta
    if args.bc_labels_dir or args.actor_init:p.error('Formal runs forbid correction labels and pretrained actor initialization')
    if args.bc_gradient_cap is not None:p.error('v20 uses explicit schedule, no gradient cap')
    if args.num_critics<2 or args.utd<1 or args.bc_decay_steps<1:p.error('Invalid ensemble/UTD/schedule')
    if not 0<=args.bc_anchor_updates<=args.offline_updates:p.error('Invalid BC anchor budget')
    if not math.isfinite(args.online_bc_final) or args.online_bc_final<0:p.error('Invalid BC final weight')
    if args.backup_entropy or args.cql_importance_sample or args.max_backup_actions!=1 or args.policy_delay!=1:p.error('v20 protocol uses nonentropy one-action backup, mean ensemble actor and one actor update per call')
    if not math.isfinite(args.bc_weight) or args.bc_weight<=0:p.error('BC weight must be finite and positive')
    if args.online_bc_weight is not None and (not math.isfinite(args.online_bc_weight) or args.online_bc_weight<=0):p.error('Invalid online BC weight')
    if args.algorithm=='bc' and args.online_steps:p.error('BC baseline requires --online-steps 0')
    if args.algorithm=='bc' and args.critic_warmup_updates:p.error('BC baseline cannot warm up critic')
    if args.bc_gradient_cap is not None and args.bc_gradient_cap<0:p.error('BC gradient cap must be nonnegative')
    if args.max_backup_actions<1 or args.critic_warmup_updates<0:p.error('Invalid backup count or warmup budget')
    if not 0<=args.bc_early_fraction<=1: p.error('BC early fraction must be between 0 and 1')
    if not 0<=args.bc_extra_fraction<=1: p.error('BC extra fraction must be between 0 and 1')
    if args.table_collision_z!=0. and not args.evaluate_only:
        p.error('Training buffer uses collision z=0; rebuild termination labels before training at another height')
    output=args.output; output.mkdir(parents=True,exist_ok=False)
    (output/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    (output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    data=Dataset(args); agent=Agent(args,data.data)
    replay=[]; episode=0; start_online=0
    if args.resume:
        saved=torch.load(args.resume,map_location=DEVICE,weights_only=False)
        if saved['provenance'].get('kind')!='formal_calql_ensemble_v20':raise ValueError('Formal v20 resume only accepts a formal v20 checkpoint')
        if saved['args']['architecture']!=args.architecture or saved['args']['algorithm']!=args.algorithm:
            raise ValueError('Cannot change method while restoring optimizer state')
        agent.load_state_dict(saved['agent'])
        replay=saved['online_replay']; episode=saved['episode']; start_online=saved['online_steps']
        torch.set_rng_state(saved['torch_rng'].cpu()); torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]); data.rng.bit_generator.state=saved['numpy_rng']; data.bc_rng.bit_generator.state=saved['bc_numpy_rng']
    provenance=dict(kind='CalQL_BC_KMPC_offline_to_online_RL',dataset=str(args.dataset),dataset_sha256=digest(args.dataset),koopman=agent.template['koopman'],actor_initialization='fresh_cost_network' if args.actor_init is None else str(args.actor_init),critic_initialization='fresh_twin_Q',reward='-0.02+20*tip_progress_before_contact+1000*object_progress+10*contact_event+100*success-10*failure',reward_scale=args.reward_scale,expert_queries_online=0,offline_transitions=len(data.data),success_transitions=len(data.success),original_discount_zero_count=int((data.data.discount==0).sum()),reward_relabel_max_change=float(np.abs(data.arrays['r']-data.data.reward).max()),environment_collision_z=args.table_collision_z)
    if args.resume:
        if provenance['dataset_sha256']!=saved['provenance']['dataset_sha256']:
            raise ValueError('Continuation requires the original dataset; new data needs a separate explicit migration')
        provenance.update(parent_checkpoint=str(args.resume),parent_checkpoint_sha256=digest(args.resume),
            root_actor_initialization=saved['provenance'].get('root_actor_initialization',saved['provenance']['actor_initialization']),
            actor_initialization='restored_full_RL_state',critic_initialization='restored_full_RL_state')
    provenance['offline_bc_extra_sources']=data.bc_extra_manifest
    provenance['offline_bc_extra_rows']=0 if data.bc_extra is None else len(data.bc_extra['s'])
    provenance['method_name']=('BC-MLP' if args.architecture=='mlp' else 'BC-KMPC') if args.algorithm=='bc' else ('Cal-QL-BC-MLP' if args.architecture=='mlp' else 'Cal-QL-BC-KMPC')
    provenance['kind']='formal_calql_ensemble_v20'
    provenance['normalization_dataset']=str(args.normalization_dataset) if args.normalization_dataset else str(args.dataset)
    provenance['normalization_dataset_sha256']=digest(args.normalization_dataset or args.dataset)
    provenance['bc_eligible_rows']=len(data.success)
    provenance['critic_warmup']=dict(mode=args.critic_warmup_mode,updates=args.critic_warmup_updates,actor_updates=0,
        interpretation='TD+CalQL warmup in the v18 matrix; behavior MC supplies CalQL calibration bounds, not an additional MC regression loss')
    provenance['bc_gradient_cap']=args.bc_gradient_cap
    provenance['max_backup_actions']=args.max_backup_actions
    provenance['reward_version']=args.reward_version
    provenance['reward']=('legacy formula retained' if args.reward_version=='legacy' else 'See frozen formal_reward_v9.py; same offline/online transition reward')
    provenance['reward_source_sha256']=digest(Path(reward_definition.__file__))
    (output/'formal_reward_v9.py').write_bytes(Path(reward_definition.__file__).read_bytes())
    provenance['actor_mean_network_parameters']=sum(p.numel() for p in agent.actor.controller.parameters())
    provenance['bc_sampling']='Independent success-only BC batch,25% early-step oversampling; BC RNG seed=training seed+18001, unaffected by critic warmup or online replay RNG.'
    provenance['bc_rng_seed']=args.seed+18001
    provenance['actor_loss']='RL states from full mixed batch; separate original-success BC batch in every actor update. BC controls use only the latter.'
    provenance['persistent_mc_regression']=False
    provenance['num_critics']=args.num_critics
    provenance['ensemble_protocol']='All heads TD and offline CalQL, mean reduction over heads; random two target minimum; actor ensemble mean. LayerNorm already present in v18.'
    provenance['online_update_protocol']='UTD critic substeps per interaction; exactly one actor/BC/temperature update on final substep.'
    provenance['bc_schedule']=dict(offline=args.bc_weight,anchor_updates=args.bc_anchor_updates,online_start=args.online_bc_weight,online_final=args.online_bc_final,decay_steps=args.bc_decay_steps)
    if args.algorithm!='bc':provenance['method_name']='Cal-QL-RLPD-BC-'+args.architecture.upper() if args.num_critics>2 else 'Cal-QL-SAC-BC-'+args.architecture.upper()
    provenance['actor_loss']='Initial offline BC-only actor stage while critic learns; then ensemble-mean Q/entropy plus original-success BC. Online BC decreases by actor-update count.'
    provenance['reference']='https://github.com/ikostrikov/rlpd; task-specific CalQL offline pretraining, BC anchor/schedule and UTD5 are explicit adaptations.'
    provenance['diagnostic_action_change']='Actual full optimizer-step physical action RMS; not a decomposition of Q and BC contributions.'
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2))
    def checkpoint(phase,step):
        path=output/f'{phase}_{step:06d}.pt'
        torch.save(dict(kind='calql_bc_kmpc_o2o_v1',args=vars(args),agent=agent.state_dict(),online_replay=replay,episode=episode,online_steps=step if phase=='online' else start_online,phase=phase,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=data.rng.bit_generator.state,bc_numpy_rng=data.bc_rng.bit_generator.state,provenance=provenance),path)
        return path
    if args.evaluate_only:
        evaluate(agent,args,output,'evaluation',start_online); return
    start=time.time()
    for warmup in range(agent.critic_warmup_updates+1,args.critic_warmup_updates+1):
        m=agent.warmup_critic(data.sample(args.batch_size))
        if warmup%100==0:emit(output/'metrics.jsonl',dict(phase='critic_warmup',step=warmup,elapsed=time.time()-start,**m))
    if args.critic_warmup_updates and not args.resume:checkpoint('critic_warmup',args.critic_warmup_updates)
    if not args.resume or saved['phase'] in ('offline','critic_warmup'):
        for step in range(agent.offline_actor_updates+1,args.offline_updates+1):
            b=data.sample(args.batch_size)
            bc=data.sample(args.batch_size,True)
            m=agent.update(b,bc,'offline',diagnose=step%100==0)
            if step%100==0: emit(output/'metrics.jsonl',dict(phase='offline',step=step,elapsed=time.time()-start,**m))
            if step%args.eval_interval==0 or step==args.offline_updates or step==args.bc_anchor_updates:
                checkpoint('offline',step)
                if not args.no_eval: evaluate(agent,args,output,'offline',step)
    for group in agent.aopt.param_groups: group['lr']=args.online_actor_lr
    step=start_online
    while step<args.online_steps:
        env=RewardAlignedEnvironment(baseline.SCENARIO,episode_steps=2000,absolute_action_limit=.6,max_action_delta=None,muscle_torque_scale=45.,synchronize_contact_phase=True)
        if args.table_collision_z!=env.push_config.table_collision_z:
            config=replace(env.push_config,table_collision_z=args.table_collision_z); env.push_config=config; env.task.config=config
        target=env.push_config.target_initial_center.copy(); goal=env.push_config.goal_center.copy()
        target[:2]+=data.rng.uniform(-args.jitter_mm/1000,args.jitter_mm/1000,2); goal[:2]+=data.rng.uniform(-args.jitter_mm/1000,args.jitter_mm/1000,2)
        obs,_=env.reset(seed=10000+episode,options={'route_side':1,'target_center':target,'goal_center':goal})
        prev=np.zeros(18,np.float32); previous_object=None; total=0.; t=0
        episode_start=len(replay)
        try:
            while True:
                s,current=baseline.online.task_state(obs,env,previous_object)
                with torch.no_grad(): action=agent.action(torch.as_tensor(s,device=DEVICE).unsqueeze(0),torch.as_tensor(prev,device=DEVICE).unsqueeze(0),deterministic=False)[0].cpu().numpy()
                action=np.clip(action+data.rng.normal(0,args.exploration_noise,18),-.6,.6).astype(np.float32)
                obs,old_reward,terminated,truncated,info=env.step(action)
                action=np.asarray(info['applied_absolute_action'],np.float32)
                ns,_=baseline.online.task_state(obs,env,current)
                success=bool(info.get('is_success',False)); failure=bool(info.get('task_failure',False))
                reward=float(reward_fn(s,ns,success,failure))
                if abs(reward-old_reward)>1e-5: raise AssertionError('Online replay/environment reward mismatch')
                replay.append(dict(s=s,ns=ns,p=prev.copy(),a=action.copy(),r=np.float32(reward),discount=np.float32(not(terminated or truncated)),mc=np.float32(0),mc_valid=np.float32(0),offline=np.float32(0)))
                prev=action.copy(); previous_object=current; total+=reward; t+=1; step+=1
                for critic_substep in range(args.utd):
                    ids=data.rng.integers(len(replay),size=args.batch_size//2)
                    on={k:torch.as_tensor(np.stack([replay[i][k] for i in ids]),device=DEVICE) for k in data.rows}
                    off=data.sample(args.batch_size-len(ids))
                    b={k:torch.cat((off[k],on[k])) for k in off}
                    do_actor=critic_substep==args.utd-1
                    bc=data.sample(args.batch_size,True) if do_actor else None
                    m=agent.update(b,bc,'online',diagnose=do_actor and step%100==0,actor_update=do_actor)
                if step%100==0: emit(output/'metrics.jsonl',dict(phase='online',step=step,replay_size=len(replay),elapsed=time.time()-start,**m))
                if terminated or truncated or step>=args.online_steps: break
            if terminated or truncated:
                running=0.
                for row in reversed(replay[episode_start:]):
                    running=float(row['r'])+args.gamma*float(row['discount'])*running
                    row['mc']=np.float32(running); row['mc_valid']=np.float32(1)
            emit(output/'episodes.jsonl',dict(episode=episode,online_steps=step,steps=t,success=success,collision=failure,return_value=total,goal_distance_m=float(env.task.goal_distance),truncated_by_budget=not(terminated or truncated)))
        finally: env.close()
        episode+=1
        # Checkpoints at episode boundaries ensure resumable simulator state.
        if step//args.online_eval_interval>start_online//args.online_eval_interval or step>=args.online_steps:
            checkpoint('online',step)
            if not args.no_eval: evaluate(agent,args,output,'online',step)
            start_online=step
    (output/'completed.json').write_text(json.dumps(dict(offline_critic_updates=agent.offline_critic_updates,offline_actor_updates=agent.offline_actor_updates,online_critic_updates=agent.online_critic_updates,online_actor_updates=agent.online_actor_updates,online_steps=step,elapsed=time.time()-start),indent=2))

if __name__=='__main__': main()

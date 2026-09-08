"""Frozen offline parents, episode-end evaluations after5k milestones, full recovery."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

CODE=Path(__file__).resolve().parent
FORMAL=CODE.parent/'formal_5seed7_20260907'
if not FORMAL.exists():FORMAL=CODE.parent/'manisoft_formal_5seed7'
sys.path.insert(0,str(FORMAL))
import train_formal as base
METHODS=['Cal-RLPD-KMPC','Cal-RLPD-lift','Cal-RLPD-raw','AWAC','IQL','Cal-QL','RLPD']

def evaluation_due(step,interval,total,evaluated,active_episode):
    if active_episode:return False
    return any(mark<=step and not any(e>=mark for e in evaluated) for mark in range(interval,total+1,interval))

def rng_state(data,scene_rng,action_rng):
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),
        numpy=np.random.get_state(),replay=copy.deepcopy(data.rng.bit_generator.state),
        bc=copy.deepcopy(data.bc_rng.bit_generator.state),scene=copy.deepcopy(scene_rng.bit_generator.state),
        action=copy.deepcopy(action_rng.bit_generator.state))

def set_rng(saved,data,scene_rng,action_rng):
    torch.set_rng_state(saved['torch'].cpu());torch.cuda.set_rng_state_all([r.cpu() for r in saved['cuda']])
    random.setstate(saved['python']);np.random.set_state(saved['numpy'])
    data.rng.bit_generator.state=saved['replay'];data.bc_rng.bit_generator.state=saved['bc']
    scene_rng.bit_generator.state=saved['scene'];action_rng.bit_generator.state=saved['action']

def initialize(cli):
    task=argparse.Namespace(method=cli.method,seed=cli.seed,dataset=cli.root/'data/mixed_success025_failure135.npz',
        prior=cli.root/'data/uff_prior.json',output=cli.output,offline_updates=10000,online_steps=12000,smoke=False)
    args,data,agent,prior=base.initialize(task)
    hashes={n:base.digest(FORMAL/n) for n in base.BUNDLE}
    check=json.loads((cli.root/'unit_checks.json').read_text());assert hashes==check['source_hashes']
    args.online_steps=12 if cli.smoke else 20000
    args.online_bc_weight=3000.;args.online_bc_final=300.;args.bc_decay_steps=10000
    args.eval_interval=4 if cli.smoke else 5000
    replay=base.Replay(data,args.online_steps);scene_rng=np.random.default_rng(cli.seed+51000)
    action_rng=np.random.default_rng(cli.seed+52000)
    parent=None
    if cli.method!='RLPD':
        parent=cli.offline_parent
        saved=torch.load(parent,map_location=base.core.DEVICE,weights_only=False)
        assert saved['method']==cli.method and saved['phase']=='offline' and saved['online_steps']==0
        assert saved['provenance']['source_hashes']==hashes
        assert saved['provenance']['seed']==cli.seed
        assert saved['provenance']['dataset_sha256']==base.digest(task.dataset)
        assert saved['provenance']['prior_sha256']==base.digest(task.prior)
        agent.load_state_dict(saved['agent'])
        assert agent.offline_actor_updates==10000 and agent.offline_critic_updates==10000
        torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([r.cpu() for r in saved['cuda_rng']])
        data.rng.bit_generator.state=saved['replay_rng'];data.bc_rng.bit_generator.state=saved['bc_rng']
        scene_rng.bit_generator.state=saved['scene_rng'];action_rng.bit_generator.state=saved['action_rng']
    agent.set_online_lr()
    provenance=dict(kind='formal_online20k_bc3000to300_v1',method=cli.method,seed=cli.seed,
        source_sha256=base.digest(__file__),formal_source_hashes=hashes,test=cli.smoke,
        dataset_sha256=base.digest(task.dataset),prior_sha256=base.digest(task.prior),
        scenes_sha256=base.digest(cli.scenes),parent=str(parent) if parent else None,
        parent_sha256=base.digest(parent) if parent else None,inherited_offline_updates=0 if parent is None else 10000,
        new_offline_updates=0,extra_correction_labels=0,expert_queries=0,
        protocol=dict(online_steps=args.online_steps,eval_interval=args.eval_interval,
            bc_start=3000,bc_final=300,bc_decay_steps=10000,eval_per_split=10,
            evaluation_timing='First episode end at/after each5k milestone; exact20k final; checkpoint also at exact5k'),
        resume_semantics='Save actor/critic/target/optimizers/replay/RNG and active episode requested actions; reconstruct simulator with deterministic replay, verify state, restore RNG. Eval does not reset training episode.')
    return args,data,agent,replay,scene_rng,action_rng,provenance

class Trainer:
    def __init__(self,cli):
        self.cli=cli;self.output=cli.output;self.output.mkdir(parents=True,exist_ok=False)
        self.args,self.data,self.agent,self.replay,self.scene_rng,self.action_rng,self.provenance=initialize(cli)
        self.step=0;self.episode=0;self.context=None;self.env=None;self.obs=None
        self.previous=np.zeros(18,np.float32);self.old_object=None;self.evaluated=[]
        self.scenes=json.loads(cli.scenes.read_text())['scenes']
        assert len(self.scenes)==20
        assert all(sum(s['split']==split for s in self.scenes)==10 for split in ('id5','outer5to20'))
        if cli.resume:
            saved=torch.load(cli.resume,map_location=base.core.DEVICE,weights_only=False)
            assert saved['provenance']['source_sha256']==self.provenance['source_sha256']
            for k in ('kind','method','seed','test','dataset_sha256','prior_sha256','scenes_sha256','protocol'):
                assert saved['provenance'][k]==self.provenance[k],k
            self.agent.load_state_dict(saved['agent']);self.replay.load(saved['replay'])
            self.step=saved['step'];self.episode=saved['episode'];self.context=saved['context'];self.evaluated=saved['evaluated']
            if self.context is not None:self.reconstruct(saved['current_task_state'])
            set_rng(saved['rng'],self.data,self.scene_rng,self.action_rng)
            self.provenance['resume_parent']=str(cli.resume);self.provenance['resume_sha256']=base.digest(cli.resume)
        (self.output/'provenance.json').write_text(json.dumps(self.provenance,indent=2))
        (self.output/'args.json').write_text(json.dumps(vars(self.args),default=str,indent=2))
        (self.output/'train_20k.py').write_bytes(Path(__file__).read_bytes())
        (self.output/'evaluation_scenes.json').write_bytes(cli.scenes.read_bytes())
        self.start=time.time()

    def reset_env(self,context):
        self.env=base.make_env()
        self.obs,_=self.env.reset(seed=context['seed'],options=dict(route_side=1,
            target_center=context['target'],goal_center=context['goal']))
        self.previous=np.zeros(18,np.float32);self.old_object=None

    def reconstruct(self,expected):
        self.reset_env(self.context)
        for requested in self.context['requested_actions']:
            _,obj=base.core.baseline.online.task_state(self.obs,self.env,self.old_object)
            self.obs,_,done,trunc,info=self.env.step(requested)
            assert not(done or trunc),'A saved active episode must not have terminated'
            self.previous=np.asarray(info['applied_absolute_action'],np.float32);self.old_object=obj
        state,_=base.core.baseline.online.task_state(self.obs,self.env,self.old_object)
        assert np.array_equal(state,expected),'Simulator reconstruction changed task state'

    def new_episode(self):
        probe=base.make_env()
        try:target=probe.push_config.target_initial_center.copy();goal=probe.push_config.goal_center.copy()
        finally:probe.close()
        target[:2]+=self.scene_rng.uniform(-.005,.005,2);goal[:2]+=self.scene_rng.uniform(-.005,.005,2)
        self.context=dict(seed=10000+self.episode,target=target,goal=goal,begin=self.replay.n,t=0,total=0.,requested_actions=[])
        self.reset_env(self.context)
        base.emit(self.output/'training_resets.jsonl',dict(episode=self.episode,seed=self.context['seed'],
            target_center=target.tolist(),goal_center=goal.tolist(),step=self.step))

    def learn(self,updates=1):
        for _ in range(updates):
            for sub in range(self.args.utd):
                b=base.batch(self.data,self.replay,self.args.batch_size,
                    'uniform_union' if self.cli.method in ('AWAC','IQL') else 'half')
                actor=sub==self.args.utd-1
                if self.cli.method in base.MAIN:
                    m=self.agent.update(b,self.data.sample(self.args.batch_size,True) if actor else None,'online',
                        diagnose=actor and self.step%100==0,actor_update=actor)
                else:m=self.agent.update(b,'online',actor_update=actor)
            if self.agent.online_actor_updates%100==0 or self.cli.smoke:
                base.emit(self.output/'metrics.jsonl',dict(phase='online',step=self.step,elapsed=time.time()-self.start,
                    replay_size=self.replay.n,**m))

    def checkpoint(self):
        state=None
        if self.context is not None:state,_=base.core.baseline.online.task_state(self.obs,self.env,self.old_object)
        path=self.output/f'online_{self.step:06d}.pt'
        torch.save(dict(provenance=self.provenance,args=vars(self.args),agent=self.agent.state_dict(),
            replay=self.replay.state_dict(),rng=rng_state(self.data,self.scene_rng,self.action_rng),
            step=self.step,episode=self.episode,context=self.context,current_task_state=state,evaluated=self.evaluated),path)
        return path

    def evaluate(self):
        before=rng_state(self.data,self.scene_rng,self.action_rng)
        if self.cli.smoke:
            # Test side effects are intentionally introduced to verify isolation.
            random.random();np.random.random();torch.rand(3,device='cuda')
            base.emit(self.output/'evaluation_events.jsonl',dict(step=self.step,test_only=True))
        else:base.evaluate(self.agent,self.args,self.scenes,self.output,'online',self.step)
        set_rng(before,self.data,self.scene_rng,self.action_rng)
        self.evaluated.append(self.step)

    def run(self):
        # A checkpoint made immediately before an evaluation can resume that evaluation.
        def due():return evaluation_due(self.step,self.args.eval_interval,self.args.online_steps,self.evaluated,
            active_episode=self.context is not None and not self.cli.smoke)
        if due():self.evaluate()
        self.checkpoint()
        stop=min(self.args.online_steps,self.cli.stop_after or self.args.online_steps)
        awac_warmup=2 if self.cli.smoke else 1000;awac_block=2 if self.cli.smoke else 1000
        rlpd_warmup=2 if self.cli.smoke else 5000
        try:
            while self.step<stop:
                if self.context is None:self.new_episode()
                s,obj=base.core.baseline.online.task_state(self.obs,self.env,self.old_object)
                if self.cli.method=='RLPD' and self.step<rlpd_warmup:action=self.action_rng.uniform(-.6,.6,18).astype(np.float32)
                else:
                    with torch.no_grad():action=self.agent.action(torch.as_tensor(s,device=base.core.DEVICE)[None],
                        torch.as_tensor(self.previous,device=base.core.DEVICE)[None],False)[0].cpu().numpy()
                requested=action.copy()
                self.obs,reward,done,trunc,info=self.env.step(action)
                action=np.asarray(info['applied_absolute_action'],np.float32)
                ns,_=base.core.baseline.online.task_state(self.obs,self.env,obj)
                assert abs(float(base.core.reward_fn(s,ns,bool(info.get('is_success',False)),bool(info.get('task_failure',False))))-reward)<1e-5
                self.replay.append(dict(s=s,ns=ns,p=self.previous,a=action,r=reward,
                    discount=float(not(done or trunc)),mc=0.,mc_valid=0.,offline=0.))
                self.step+=1;self.context['t']+=1;self.context['total']+=float(reward)
                self.context['requested_actions'].append(requested);self.previous=action.copy();self.old_object=obj
                if self.cli.method in base.MAIN or self.cli.method=='IQL':self.learn()
                elif self.cli.method=='RLPD' and self.step>rlpd_warmup:self.learn()
                elif self.cli.method=='AWAC' and self.step>awac_warmup and (self.step-awac_warmup)%awac_block==0:self.learn(awac_block)
                if done or trunc or self.step==self.args.online_steps:
                    self.replay.finish_mc(self.context['begin'],self.args.gamma,bool(done or trunc))
                    if self.cli.method=='Cal-QL':self.learn(self.context['t'])
                    base.emit(self.output/'episodes.jsonl',dict(episode=self.episode,online_steps=self.step,steps=self.context['t'],
                        return_value=self.context['total'],success=bool(info.get('is_success',False)),
                        collision=bool(info.get('task_failure',False)),truncated_by_budget=not(done or trunc),
                        goal_distance_m=float(self.env.task.goal_distance)))
                    self.env.close();self.env=None;self.context=None;self.episode+=1
                if self.step%self.args.eval_interval==0:
                    self.checkpoint()
                if due():
                    self.checkpoint()  # Save actual evaluated policy at its episode-end step.
                    self.evaluate();self.checkpoint()
                if self.step%100==0 or self.step==stop:
                    base.emit(self.output/'progress.jsonl',dict(step=self.step,actor_updates=self.agent.online_actor_updates,
                        critic_updates=self.agent.online_critic_updates,elapsed=time.time()-self.start))
            if self.step%self.args.eval_interval:self.checkpoint()
        finally:
            if self.env is not None:self.env.close()
        if self.step==self.args.online_steps:
            assert self.agent.offline_actor_updates==(0 if self.cli.method=='RLPD' else 10000)
            (self.output/'completed.json').write_text(json.dumps(dict(method=self.cli.method,seed=self.cli.seed,
                online_steps=self.step,evaluated=self.evaluated,online_actor_updates=self.agent.online_actor_updates,
                online_critic_updates=self.agent.online_critic_updates,new_offline_updates=0,test=self.cli.smoke),indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--stop-after',type=int)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--offline-parent',type=Path)
    cli=p.parse_args();assert cli.seed in range(20260851,20260856);assert cli.stop_after is None or cli.smoke
    Trainer(cli).run()

if __name__=='__main__':main()

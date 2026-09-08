"""Seven-method formal task runner; first requested training seed20260851 only via scheduler.

Frozen 160 episodes, shared u_ff, separate scene/BC/replay RNGs, paired ID and outer tests.
Author-config baseline equations live in official_agents; our updates use frozen v20_core.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import v20_core as core
from main_agents import MainAgent
from official_agents import OfficialAgent

METHODS=['AWAC','IQL','Cal-QL','RLPD','Cal-RLPD-KMPC','Cal-RLPD-lift','Cal-RLPD-raw','BC-MLP']
MAIN={'Cal-RLPD-KMPC','Cal-RLPD-lift','Cal-RLPD-raw','BC-MLP'}
BUNDLE=['train_formal.py','official_agents.py','main_agents.py','v20_core.py','formal_reward_v9.py','v20_defaults.json','official_manifest.json']
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def emit(path,row):
    with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

class Replay:
    def __init__(self,data,capacity):
        self.n=0;self.arrays={k:np.zeros((capacity,*v.shape[1:]),dtype=np.float32) for k,v in data.arrays.items()}
    def append(self,row):
        for k in self.arrays:self.arrays[k][self.n]=row[k]
        self.n+=1
    def sample(self,n,rng):
        ids=rng.integers(self.n,size=n)
        return {k:torch.as_tensor(v[ids],device=core.DEVICE) for k,v in self.arrays.items()}
    def finish_mc(self,start,gamma,complete):
        if not complete:return
        acc=0.
        for i in range(self.n-1,start-1,-1):
            acc=float(self.arrays['r'][i])+gamma*float(self.arrays['discount'][i])*acc
            self.arrays['mc'][i]=acc;self.arrays['mc_valid'][i]=1
    def state_dict(self):return dict(n=self.n,arrays={k:v[:self.n].copy() for k,v in self.arrays.items()})
    def load(self,state):
        self.n=state['n']
        for k,v in state['arrays'].items():self.arrays[k][:self.n]=v

def batch(data,replay,n,mixing):
    if mixing=='uniform_union':
        ids=data.rng.integers(len(data.data)+replay.n,size=n);no=int((ids>=len(data.data)).sum())
        off_ids=ids[ids<len(data.data)];on_ids=ids[ids>=len(data.data)]-len(data.data)
        return {k:torch.cat((v[off_ids],torch.as_tensor(replay.arrays[k][on_ids],device=core.DEVICE))) for k,v in data.rows.items()}
    on=replay.sample(n//2,data.rng);off=data.sample(n-n//2)
    return {k:torch.cat((off[k],on[k])) for k in off}

def make_args(cli):
    base=json.loads(Path(__file__).with_name('v20_defaults.json').read_text())
    base.update(dataset=cli.dataset,normalization_dataset=cli.dataset,output=cli.output,seed=cli.seed,
        architecture='kmpc',algorithm='bc' if cli.method=='BC-MLP' else 'calql_bc',
        gamma=.999 if cli.method in MAIN else .99,batch_size=1024 if cli.method=='AWAC' else 256,
        num_critics=10 if cli.method in MAIN or cli.method=='RLPD' else 2,utd=5 if cli.method in MAIN else 20 if cli.method=='RLPD' else 1,
        offline_updates=0 if cli.method=='RLPD' else cli.offline_updates,
        online_steps=0 if cli.method=='BC-MLP' else cli.online_steps,
        bc_anchor_updates=3 if cli.smoke else 3000,bc_decay_steps=cli.online_steps,
        critic_warmup_updates=0,bc_labels_dir=None,actor_init=None,resume=None,threads=1)
    base['offline_batch_size']=128 if cli.method=='AWAC' else base['batch_size']
    if cli.smoke:base['batch_size']=base['offline_batch_size']=64
    return argparse.Namespace(**base)

def initialize(cli):
    torch.set_num_threads(1);torch.manual_seed(cli.seed);np.random.seed(cli.seed);random.seed(cli.seed)
    args=make_args(cli);data=core.Dataset(args)
    prior=json.loads(cli.prior.read_text())
    assert len(prior['u_ff'])==18 and max(abs(x) for x in prior['u_ff'])<.6
    agent=MainAgent(args,data.data,cli.method,prior) if cli.method in MAIN else OfficialAgent(cli.method,prior['u_ff'])
    return args,data,agent,prior

def make_env():
    return core.RewardAlignedEnvironment(core.baseline.SCENARIO,episode_steps=2000,absolute_action_limit=.6,
        max_action_delta=None,muscle_torque_scale=45.,synchronize_contact_phase=True)

def evaluate(agent,args,scenes,output,phase,step):
    results=[]
    for scene in scenes:
        env=make_env();rows={k:[] for k in ('observation','action','previous_action','nodes','object')}
        try:
            obs,_=env.reset(seed=scene['seed'],options={'route_side':1,'target_center':scene['target_center'],'goal_center':scene['goal_center']})
            assert np.allclose(env.target_center,scene['target_center'],atol=1e-7)
            previous=np.zeros(18,np.float32);old_object=None;initial=float(env.task.goal_distance)
            total=0.;clearance=float('inf');collision=ground=success=False
            for t in range(2000):
                s,obj=core.baseline.online.task_state(obs,env,old_object)
                with torch.no_grad():action=agent.action(torch.as_tensor(s,device=core.DEVICE)[None],torch.as_tensor(previous,device=core.DEVICE)[None],True)[0].cpu().numpy()
                rows['observation'].append(s.copy());rows['previous_action'].append(previous.copy())
                obs,reward,done,trunc,info=env.step(action)
                previous=np.asarray(info['applied_absolute_action'],np.float32)
                rows['action'].append(previous.copy());rows['object'].append(env.target_center.copy());rows['nodes'].append(env._arm_nodes().copy())
                c,g=core.baseline.online.minimum_clearance(env);clearance=min(clearance,c)
                collision|=bool(info.get('collision',False));ground|=bool(g or info.get('ground_violation',False));success|=bool(info.get('is_success',False))
                total+=float(reward);old_object=obj
                if done or trunc or ground:break
            row=dict(seed=scene['seed'],split=scene['split'],steps=t+1,success=success,collision=collision,
                ground_violation=ground,return_value=total,goal_distance_m=float(env.task.goal_distance),
                object_progress_m=initial-float(env.task.goal_distance),wall_clearance_m=clearance,
                expert=False,expert_action_probability=0.,collision_surface_z=0.,offset_xy_m=scene['offset_xy_m'])
            if success:assert not collision and not ground
            np.savez_compressed(output/f'{phase}_{step:06d}_{scene["split"]}_seed{scene["seed"]}.npz',
                **{k:np.asarray(v) for k,v in rows.items()},expert_action=np.empty((0,18)),result=json.dumps(row),
                target=np.array(scene['target_center']),goal=np.array(scene['goal_center']))
            results.append(row)
            emit(output/'evaluation_episodes.jsonl',dict(phase=phase,step=step,**row))
        finally:env.close()
    summary=dict(phase=phase,step=step,episodes=results,actor_updates=agent.actor_updates,critic_updates=agent.critic_updates,
        splits={split:dict(successes=sum(r['success'] for r in results if r['split']==split),episodes=sum(r['split']==split for r in results)) for split in ('id5','outer5to20')})
    emit(output/'evaluations.jsonl',summary);print(json.dumps(dict(event='evaluation',phase=phase,step=step,splits=summary['splits'])),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True);p.add_argument('--scenes',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--offline-updates',type=int,default=10000)
    p.add_argument('--online-steps',type=int,default=12000);p.add_argument('--smoke',action='store_true')
    p.add_argument('--no-eval',action='store_true');p.add_argument('--resume',type=Path)
    p.add_argument('--evaluate-only',action='store_true');cli=p.parse_args()
    assert cli.seed in range(20260851,20260856)
    if not cli.smoke:assert cli.offline_updates==10000 and cli.online_steps==12000
    assert digest(cli.dataset)=='75a9840611d16dab525f75768e639f3116b8f5c84e7973b33084a4362ec48b23'
    output=cli.output;output.mkdir(parents=True,exist_ok=False)
    (output/'cli.json').write_text(json.dumps(vars(cli),default=str,indent=2))
    args,data,agent,prior=initialize(cli)
    (output/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    scene_spec=json.loads(cli.scenes.read_text());scenes=scene_spec['scenes']
    assert len(scenes)==40
    (output/'evaluation_scenes.json').write_text(json.dumps(scene_spec,indent=2))
    source_hashes={}
    for name in BUNDLE:
        source=Path(__file__).with_name(name);(output/name).write_bytes(source.read_bytes());source_hashes[name]=digest(source)
    (output/'uff_prior.json').write_text(json.dumps(prior,indent=2))
    provenance=dict(kind='manisoft_formal_7methods_v1',method=cli.method,seed=cli.seed,dataset_sha256=digest(cli.dataset),
        source_hashes=source_hashes,scenes_sha256=digest(cli.scenes),prior_sha256=digest(cli.prior),
        extra_correction_labels=0,expert_queries=0,koopman_loaded=bool(getattr(agent,'koopman_loaded',False)),
        reward='route frozen v9; common critic reward_scale0.01, common real terminal semantics; no extra affine baseline reward shift',
        actor_lr=dict(offline=1e-4,online=1e-6),critic_lr=1e-4,value_lr=1e-4,temperature_lr=1e-5,
        seed_streams=dict(BC=cli.seed+18001,replay=cli.seed,training_scenes=cli.seed+51000,random_actions=cli.seed+52000),
        official_configuration='See official_manifest.json and OFFICIAL_CONFIGS.md; PyTorch port with explicit task adaptations',
        args_scope='For author-config baselines, inherited BC/CQL/std fields in args are unused; effective baseline values are recorded below and in official_agents.py.',
        effective_baseline_config=None if cli.method in MAIN else dict(
            gamma=.99,batch_size=args.batch_size,offline_batch_size=args.offline_batch_size,num_critics=args.num_critics,utd=args.utd,
            bc_loss=False,bc_warmup=False,observation_normalization=False,gradient_clip=False,
            actor_hidden={'AWAC':[256]*4,'IQL':[256]*2,'Cal-QL':[512]*2,'RLPD':[256]*3}[cli.method],
            critic_hidden={'AWAC':[256]*2,'IQL':[256]*2,'Cal-QL':[512]*3,'RLPD':[256]*3}[cli.method],
            q_layer_norm=cli.method=='RLPD',calql_weight=1. if cli.method=='Cal-QL' else 0.,
            calql_importance_sample=cli.method=='Cal-QL',calql_max_backup_actions=10 if cli.method=='Cal-QL' else 1,
            alpha_initial=1. if cli.method in ('Cal-QL','RLPD') else 0.,
            target_entropy=-9. if cli.method=='RLPD' else -18. if cli.method=='Cal-QL' else None,
            awac_beta=2. if cli.method=='AWAC' else None,iql_expectile=.7 if cli.method=='IQL' else None,
            iql_temperature=3. if cli.method=='IQL' else None),
        u_ff_shared=True,smoke=cli.smoke)
    replay=Replay(data,max(1,args.online_steps));scene_rng=np.random.default_rng(cli.seed+51000)
    action_rng=np.random.default_rng(cli.seed+52000);episode=0;step=0
    if cli.resume:
        saved=torch.load(cli.resume,map_location=core.DEVICE,weights_only=False)
        assert saved['provenance']['kind']==provenance['kind'] and saved['method']==cli.method
        assert saved['provenance']['dataset_sha256']==provenance['dataset_sha256']
        assert saved['provenance']['source_hashes']==source_hashes
        agent.load_state_dict(saved['agent']);replay.load(saved['replay']);step=saved['online_steps'];episode=saved['episode']
        torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        data.rng.bit_generator.state=saved['replay_rng'];data.bc_rng.bit_generator.state=saved['bc_rng']
        scene_rng.bit_generator.state=saved['scene_rng'];action_rng.bit_generator.state=saved['action_rng']
        provenance['parent_sha256']=digest(cli.resume)
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2))
    def checkpoint(phase,number):
        path=output/f'{phase}_{number:06d}.pt'
        torch.save(dict(method=cli.method,phase=phase,cli=vars(cli),args=vars(args),provenance=provenance,
            agent=agent.state_dict(),replay=replay.state_dict(),episode=episode,online_steps=step,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),replay_rng=data.rng.bit_generator.state,
            bc_rng=data.bc_rng.bit_generator.state,scene_rng=scene_rng.bit_generator.state,action_rng=action_rng.bit_generator.state),path)
        return path
    if cli.evaluate_only:
        assert cli.resume;evaluate(agent,args,scenes,output,'evaluation',step);return
    start=time.time()
    for off in range(agent.offline_actor_updates+1,args.offline_updates+1):
        b=data.sample(args.offline_batch_size)
        if cli.method in MAIN:m=agent.update(b,data.sample(args.batch_size,True),'offline',diagnose=off%100==0)
        else:m=agent.update(b,'offline')
        if off%100==0 or off==args.offline_updates:emit(output/'metrics.jsonl',dict(phase='offline',step=off,elapsed=time.time()-start,**m))
        if off in (args.bc_anchor_updates,5000,args.offline_updates):checkpoint('offline',off)
    if args.offline_updates and step==0 and not cli.no_eval:evaluate(agent,args,scenes,output,'offline',args.offline_updates)
    agent.set_online_lr()
    awac_warmup=2 if cli.smoke else 1000;awac_block=2 if cli.smoke else 1000
    rlpd_start=2 if cli.smoke else 5000
    def learn_online(updates=1):
        for _ in range(updates):
            for sub in range(args.utd):
                b=batch(data,replay,args.batch_size,'uniform_union' if cli.method in ('AWAC','IQL') else 'half')
                do_actor=sub==args.utd-1
                if cli.method in MAIN:
                    m=agent.update(b,data.sample(args.batch_size,True) if do_actor else None,'online',diagnose=do_actor and step%100==0,actor_update=do_actor)
                else:m=agent.update(b,'online',actor_update=do_actor)
            if agent.online_actor_updates%100==0 or cli.smoke:
                emit(output/'metrics.jsonl',dict(phase='online',step=step,online_actor_updates=agent.online_actor_updates,
                    online_critic_updates=agent.online_critic_updates,replay_size=replay.n,elapsed=time.time()-start,**{k:v for k,v in m.items() if k not in ('online_actor_updates','online_critic_updates')}))
    while step<args.online_steps:
        env=make_env();begin=replay.n;total=0.;t=0
        try:
            target=env.push_config.target_initial_center.copy();goal=env.push_config.goal_center.copy()
            target[:2]+=scene_rng.uniform(-.005,.005,2);goal[:2]+=scene_rng.uniform(-.005,.005,2)
            emit(output/'training_resets.jsonl',dict(episode=episode,seed=10000+episode,target_center=target.tolist(),goal_center=goal.tolist()))
            obs,_=env.reset(seed=10000+episode,options={'route_side':1,'target_center':target,'goal_center':goal})
            previous=np.zeros(18,np.float32);old_object=None
            while step<args.online_steps:
                s,obj=core.baseline.online.task_state(obs,env,old_object)
                if cli.method=='RLPD' and step<rlpd_start:action=action_rng.uniform(-.6,.6,18).astype(np.float32)
                else:
                    with torch.no_grad():action=agent.action(torch.as_tensor(s,device=core.DEVICE)[None],torch.as_tensor(previous,device=core.DEVICE)[None],False)[0].cpu().numpy()
                obs,reward,done,trunc,info=env.step(action)
                action=np.asarray(info['applied_absolute_action'],np.float32)
                ns,_=core.baseline.online.task_state(obs,env,obj)
                exact=float(core.reward_fn(s,ns,bool(info.get('is_success',False)),bool(info.get('task_failure',False))))
                assert abs(exact-reward)<1e-5
                replay.append(dict(s=s,ns=ns,p=previous,a=action,r=reward,discount=float(not(done or trunc)),mc=0.,mc_valid=0.,offline=0.))
                step+=1;t+=1;total+=float(reward);previous=action.copy();old_object=obj
                if cli.method in MAIN or cli.method=='IQL':learn_online()
                elif cli.method=='RLPD' and step>rlpd_start:learn_online()
                elif cli.method=='AWAC' and step>awac_warmup and (step-awac_warmup)%awac_block==0:learn_online(awac_block)
                if done or trunc:break
            replay.finish_mc(begin,args.gamma,bool(done or trunc))
            if cli.method=='Cal-QL':learn_online(t)
            emit(output/'episodes.jsonl',dict(episode=episode,online_steps=step,steps=t,return_value=total,
                success=bool(info.get('is_success',False)),collision=bool(info.get('task_failure',False)),
                truncated_by_budget=not(done or trunc),goal_distance_m=float(env.task.goal_distance)))
        finally:env.close()
        episode+=1
        if step>=args.online_steps:checkpoint('online',step)
    if args.online_steps and not cli.no_eval:evaluate(agent,args,scenes,output,'online',step)
    (output/'completed.json').write_text(json.dumps(dict(method=cli.method,seed=cli.seed,online_steps=step,
        actor_updates=agent.actor_updates,critic_updates=agent.critic_updates,offline_actor_updates=agent.offline_actor_updates,
        online_actor_updates=agent.online_actor_updates,offline_critic_updates=agent.offline_critic_updates,
        online_critic_updates=agent.online_critic_updates,elapsed=time.time()-start),indent=2))
    print(json.dumps(dict(event='completed',method=cli.method,seed=cli.seed,online_steps=step)),flush=True)

if __name__=='__main__':main()

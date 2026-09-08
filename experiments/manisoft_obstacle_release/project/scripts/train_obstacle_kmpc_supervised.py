"""Success-data KMPC distillation and unassisted simulation evaluation.

Uses the existing frozen Koopman + differentiable QP actor, with no expert or
reference action at policy evaluation. Original runs and buffers are immutable.
"""
from pathlib import Path
import argparse
import json
import time
import hashlib
from dataclasses import replace
import os
import sys
import numpy as np
import torch
PROJECT=Path(os.environ.get('MANISOFT_PUSH_PROJECT','/root/autodl-tmp/AC-MPC/manisoft_wall_bypass_sac/AC-MPC'))
sys.path.insert(0,str(PROJECT/'scripts'))
import train_manisoft_push_online_kmpc_nominal_ffcentered_expertfix as online
from previous_action_push_kmpc_actor import enable_previous_action

ROOT = Path('/root/autodl-tmp/AC-MPC/manisoft_wall_bypass_sac/finetune_negx5cm')
SOURCE = ROOT/'offline_calrlpdkmpc_proximity_reward04_contact10_scale50_stepneg04_newkoop_solver05_40k_v1/checkpoint_040000.pt'
SCENARIO = PROJECT/'configs/manisoft_obstacle_push_rewardfix_objprog1000_collisionneg10.yaml'

def log(path, row):
    print(json.dumps(row), flush=True)
    with path.open('a') as f:
        f.write(json.dumps(row)+'\n')

def make_expert():
    return online.RecoveryExpert(
        model_path=ROOT/'shift5_fresh_nosafety_4k/bc_initial_model.zip',
        vecnormalize_path=ROOT/'shift5_fresh_nosafety_4k/bc_initial_vecnormalize.pkl',
        teacher_path=ROOT/'push_teacher_from_success_0003.npz',
        teacher_task_path=ROOT/'task_config_shift5_10mm.yaml',
        device='cpu',residual_scale=.01,max_delta=.008,action_scale=1.,
        search_before=150,search_after=150)

def rollout(learner, args, seed, jitter, expert=None, save=None, beta=1.):
    env = online.ManiSoftKinematicPushEnv(SCENARIO, episode_steps=2000,
        absolute_action_limit=.6, max_action_delta=None,
        muscle_torque_scale=45., synchronize_contact_phase=True)
    if getattr(args,'table_collision_z',None) is not None:
        config=replace(env.push_config,table_collision_z=args.table_collision_z)
        env.push_config=config
        env.task.config=config
    rows = {k: [] for k in ('observation','action','previous_action','nodes','object','expert_action')}
    try:
        rng = np.random.default_rng(seed)
        target=env.push_config.target_initial_center.copy()
        goal=env.push_config.goal_center.copy()
        target[:2]+=rng.uniform(-jitter,jitter,2)
        goal[:2]+=rng.uniform(-jitter,jitter,2)
        obs,_=env.reset(seed=seed,options={'route_side':1,'target_center':target,'goal_center':goal})
        if expert: expert.align(env,0)
        prev=np.zeros(18,np.float32)
        previous_object=None
        initial=float(env.task.goal_distance)
        clearance=float('inf')
        total=0.
        collision=ground=success=False
        for step in range(2000):
            state,current_object=online.task_state(obs,env,previous_object)
            if expert:
                if learner is not None and step>0 and step%20==0:
                    expert.align(env,expert.reference_index)
                label,_,_=expert.action(env,obs,prev)
                rows['expert_action'].append(label.copy())
            if expert and (learner is None or rng.random()<beta):
                action=label
            else:
                with torch.no_grad():
                    st=torch.as_tensor(state,device=learner.device).unsqueeze(0)
                    pr=torch.as_tensor(prev,device=learner.device).unsqueeze(0)
                    action=learner.actor.sample(learner._encode(st),deterministic=True,previous_action=pr)[0][0].cpu().numpy()
            rows['observation'].append(state.copy())
            rows['previous_action'].append(prev.copy())
            obs,reward,done,trunc,info=env.step(action)
            prev=np.asarray(info.get('applied_absolute_action',action),np.float32).copy()
            rows['action'].append(prev.copy())
            rows['nodes'].append(env._arm_nodes().copy())
            rows['object'].append(env.target_center.copy())
            c,g=online.minimum_clearance(env)
            clearance=min(clearance,c)
            ground |= bool(g)
            collision |= bool(info.get('collision',False))
            success |= bool(info.get('is_success',False))
            total+=float(reward)
            previous_object=current_object
            if done or trunc or g: break
        result=dict(seed=seed,jitter_m=jitter,steps=step+1,success=success,
            collision=collision,ground_violation=ground,return_value=total,
            goal_distance_m=float(env.task.goal_distance),
            object_progress_m=initial-float(env.task.goal_distance),
            wall_clearance_m=clearance,expert=expert is not None,
            expert_action_probability=beta if expert is not None else 0.,
            collision_surface_z=float(env.push_config.table_collision_z))
        if save:
            np.savez_compressed(save,**{k:np.asarray(v) for k,v in rows.items()},
                result=json.dumps(result),goal=goal,target=target)
        return result
    finally: env.close()

def build(args):
    source=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    c=source['config']
    dataset=online.ManiSoftPushOfflineDataset(source['dataset'],gamma=c['discount'],behavior_clone_success_only=True)
    _,_,learner=online.build_learner(source['method'],Path(source['koopman']['path']),dataset,
        seed=int(source['seed']),device='cuda',updates=c['offline_updates'],batch_size=256,
        horizon=c['kmpc_horizon'],solver_iterations=source['solver_iterations'],
        discount=c['discount'],ff_centered=source.get('ff_centered_residual',False),
        nominal_cancelled_qp=source.get('nominal_cancelled_qp',False),
        u_ff=np.asarray(source['u_ff'],np.float32) if source.get('u_ff') is not None else None,
        state_center_correction_scale=source.get('state_center_correction_scale') or .3,
        action_center_correction_scale=source.get('action_center_correction_scale') or .3,
        base_action_r_scale=source.get('base_action_r_scale') or 1.)
    history=bool(source.get('previous_action_context',False))
    if history:
        enable_previous_action(learner.actor)
        learner.actor_optimizer=torch.optim.Adam((p for p in learner.actor.parameters() if p.requires_grad),lr=c['actor_learning_rate'])
    learner_state=source['learner']
    if history:
        # These are actor-distillation checkpoints, not RL optimizer resumes.
        # Old runs retain the parent's RL optimizer; use fresh matching groups.
        learner_state={**learner_state,'actor_optimizer':learner.actor_optimizer.state_dict()}
    learner.load_state_dict(learner_state,restore_sampling_rng=False)
    if args.previous_action_context and not history:
        enable_previous_action(learner.actor)
    source['previous_action_context']=history or args.previous_action_context
    # Rebind after replacing the first layer; stale optimizer references must
    # never be carried into a future RL fine-tune checkpoint.
    if source['previous_action_context']:
        learner.actor_optimizer=torch.optim.Adam((p for p in learner.actor.parameters() if p.requires_grad),lr=c['actor_learning_rate'])
    learner.actor.set_max_action_delta(None)
    if args.action_center_scale is not None:
        learner.actor.action_center_correction_scale=args.action_center_scale
        source['action_center_correction_scale']=args.action_center_scale
    return source,dataset,learner

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['expert','fit','eval','dagger'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=SOURCE)
    p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--eval-interval',type=int,default=1000)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--expert-data',type=Path)
    p.add_argument('--action-center-scale',type=float)
    p.add_argument('--previous-action-context',action='store_true')
    p.add_argument('--iterations',type=int,default=8)
    p.add_argument('--dagger-updates',type=int,default=2000)
    p.add_argument('--eval-episodes',type=int,default=5)
    p.add_argument('--eval-jitter',type=float,default=.005)
    p.add_argument('--table-collision-z',type=float)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    (args.output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (args.output/'source_sha256.txt').write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    if args.mode=='expert':
        expert=make_expert()
        for i,jitter in enumerate([0.,.005,.005]):
            result=rollout(None,args,args.seed+i,jitter,expert,args.output/f'episode_{i}.npz')
            log(args.output/'eval.jsonl',result)
        return
    source,data,learner=build(args)
    if args.mode=='eval':
        for i,jitter in enumerate([0.]+[args.eval_jitter]*(args.eval_episodes-1)):
            log(args.output/'eval.jsonl',rollout(learner,args,args.seed+i,jitter,save=args.output/f'episode_{i}.npz'))
        return
    if args.fresh:
        for layer in learner.actor.controller:
            if isinstance(layer,torch.nn.Linear): layer.reset_parameters()
        torch.nn.init.zeros_(learner.actor.controller[-1].weight)
        torch.nn.init.zeros_(learner.actor.controller[-1].bias)
    success=np.flatnonzero(data.behavior_clone_mask>.5)
    ids=np.unique(data.episode_id[success])
    rng.shuffle(ids)
    val_ids=ids[:max(1,len(ids)//10)]
    train_idx=success[~np.isin(data.episode_id[success],val_ids)]
    val_idx=success[np.isin(data.episode_id[success],val_ids)]
    log(args.output/'metrics.jsonl',dict(training_transitions=len(train_idx),validation_transitions=len(val_idx),validation_episode_ids=val_ids.tolist(),objective='deterministic_action_MSE_through_KMPC_QP',actor_type=type(learner.actor).__name__))
    with torch.no_grad():
        encoded=torch.cat([learner._encode(torch.as_tensor(data.observation[i:i+2048],device='cuda')) for i in range(0,len(data),2048)])
    actions=torch.as_tensor(data.action,device='cuda')
    previous=torch.as_tensor(data.previous_action,device='cuda')
    optimizer=torch.optim.Adam(learner.actor.controller.parameters(),lr=args.lr)
    if args.expert_data:
        archives=[np.load(p) for p in sorted(args.expert_data.glob('episode_*.npz'))]
        ex_obs=np.concatenate([a['observation'] for a in archives])
        ex_act=np.concatenate([a['action'] for a in archives])
        ex_prev=np.concatenate([a['previous_action'] for a in archives])
        with torch.no_grad():
            ex_encoded=learner._encode(torch.as_tensor(ex_obs,device='cuda'))
        ex_actions=torch.as_tensor(ex_act,device='cuda')
        ex_previous=torch.as_tensor(ex_prev,device='cuda')
        for a in archives: a.close()
    else:
        ex_encoded=ex_actions=ex_previous=None
    starts=np.r_[0,np.flatnonzero(np.diff(data.episode_id))+1]
    episode_steps=np.arange(len(data))-starts[data.episode_id]
    early_idx=train_idx[episode_steps[train_idx]<50]
    def update_step():
        idx=(np.r_[rng.choice(train_idx,192),rng.choice(early_idx,64)]
            if args.mode=='dagger' else rng.choice(train_idx,256))
        x,y,prev=encoded[idx],actions[idx],previous[idx]
        if ex_encoded is not None:
            ei=rng.integers(len(ex_encoded),size=256)
            x=torch.cat((x,ex_encoded[ei]))
            y=torch.cat((y,ex_actions[ei]))
            prev=torch.cat((prev,ex_previous[ei]))
        pred=learner.actor.sample(x,deterministic=True,previous_action=prev)[0]
        loss=((pred-y)/.6).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(learner.actor.controller.parameters(),10.)
        if not torch.isfinite(loss) or not torch.isfinite(grad): raise FloatingPointError('nonfinite distillation')
        optimizer.step()
        return loss,grad
    def save_checkpoint(step):
        cp=dict(source)
        cp.update(learner=learner.state_dict(),update=step,training_objective='success_KMPC_MSE_with_online_expert_labels' if args.mode=='dagger' else 'success_only_KMPC_action_MSE',parent_checkpoint=str(args.checkpoint),supervised_optimizer=optimizer.state_dict(),critic_updated_during_supervised_training=False)
        torch.save(cp,args.output/f'checkpoint_{step:06d}.pt')
    start=time.time()
    for step in range(1,args.updates+1):
        loss,grad=update_step()
        if step%100==0:
            with torch.no_grad():
                vi=rng.choice(val_idx,min(1024,len(val_idx)),replace=False)
                vp=learner.actor.sample(encoded[vi],deterministic=True,previous_action=previous[vi])[0]
                rmse=(vp-actions[vi]).square().mean().sqrt().item()
            log(args.output/'metrics.jsonl',dict(update=step,loss=loss.item(),validation_action_rmse=rmse,gradient_norm=float(grad),elapsed=time.time()-start))
        if step%args.eval_interval==0 or step==args.updates:
            save_checkpoint(step)
            result=rollout(learner,args,args.seed,0.,save=args.output/f'rollout_{step:06d}.npz')
            log(args.output/'eval.jsonl',dict(update=step,**result))
    if args.mode=='dagger':
        expert=make_expert()
        for iteration in range(args.iterations):
            beta=[.8,.6,.4,.2,0.,0.,0.,0.][min(iteration,7)]
            path=args.output/f'collection_{iteration:02d}.npz'
            collected=rollout(learner,args,1007+iteration,.003,expert,path,beta)
            log(args.output/'collection.jsonl',dict(iteration=iteration,**collected))
            with np.load(path) as a, torch.no_grad():
                nx=learner._encode(torch.as_tensor(a['observation'],device='cuda'))
                ny=torch.as_tensor(a['expert_action'],device='cuda')
                npv=torch.as_tensor(a['previous_action'],device='cuda')
                ex_encoded=nx if ex_encoded is None else torch.cat((ex_encoded,nx))
                ex_actions=ny if ex_actions is None else torch.cat((ex_actions,ny))
                ex_previous=npv if ex_previous is None else torch.cat((ex_previous,npv))
            for _ in range(args.dagger_updates): loss,grad=update_step()
            step=args.updates+(iteration+1)*args.dagger_updates
            save_checkpoint(step)
            result=rollout(learner,args,args.seed,0.,save=args.output/f'rollout_{step:06d}.npz')
            log(args.output/'eval.jsonl',dict(update=step,iteration=iteration,loss=loss.item(),**result))

if __name__=='__main__': main()

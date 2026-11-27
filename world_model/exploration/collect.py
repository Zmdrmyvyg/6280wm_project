"""New simulator counterfactual trajectories,using the course state-restore API.

Preserve complete history,actuator targets and clock. Keep failed trajectories;
runtime exceptions fail the owning task rather than silently dropping examples.
"""
import argparse
from collections import deque
import copy
import io
import json
import os
import sys
import tarfile
from pathlib import Path
import numpy as np
import torch
import mujoco
from common import ROOT,RUN,BASE,check_sources,write,sha
from ensemble import load as load_ensemble

sys.path.insert(0,str(ROOT/'box_count_mpc_20261125'))
from controller import Agent
from assignment.training.data.task import restore_env,STATE_SPEC
from assignment.training.data.signals import tower
from cube_pick.recording import scene_config
from cube_pick.varied_boxes import VariedBoxEnv


def snapshot(sim):
    state=np.empty(mujoco.mj_stateSize(sim.model,STATE_SPEC),np.float64)
    mujoco.mj_getState(sim.model,sim.data,state,STATE_SPEC)
    return dict(state=state,history=copy.deepcopy(sim.history),targets=sim.targets.copy(),
        elapsed=sim.elapsed_steps,status=sim.status,stop=sim.stop_reason,fin=sim.finalization_steps,start=sim.start_time)


def restore(sim,saved):
    mujoco.mj_setState(sim.model,sim.data,saved['state'],STATE_SPEC);mujoco.mj_forward(sim.model,sim.data)
    sim.targets=saved['targets'].copy();sim.data.ctrl[:]=sim.targets
    sim.history=copy.deepcopy(saved['history']);sim.elapsed_steps=saved['elapsed'];sim.start_time=saved['start']
    sim.status= saved['status'];sim.stop_reason=saved['stop'];sim.finalization_steps=saved['fin'];sim.data.warning.number[:]=0


def tile(sim):return np.ascontiguousarray(np.concatenate(list(sim.render()),axis=1))


@torch.no_grad()
def encode(agent,frames):
    values=[]
    for first in range(0,len(frames),32):
        x=torch.from_numpy(np.ascontiguousarray(frames[first:first+32])).cuda()[:,None]
        with agent._autocast():raw=agent.encoder.encode(x)[:,0].float()
        values.append((raw-agent.z_mean)/agent.z_std)
    return torch.cat(values)


@torch.no_grad()
def candidates(agent,ensemble,ctx,goal,seed):
    generator=torch.Generator(device='cuda').manual_seed(seed)
    blocks=agent.policy.sample(ctx[None].expand(40,-1,-1),16,10,0,generator).float()
    mean=torch.as_tensor(agent.a_mean,device='cuda');std=torch.as_tensor(agent.a_std,device='cuda')
    raw=(blocks*std+mean).clamp(-1,1).reshape(40,16,5,25)
    selected=[raw[i].clone() for i in range(8)]
    # Temporally correlated perturbations only in the block actually replanned.
    # Later controls remain policy-generated;all executed clipped actions are saved.
    for i,sigma in enumerate((.05,.1,.2,.2)):
        plan=raw[i].clone()
        noise=torch.randn(1,25,device='cuda',generator=generator).expand(5,-1)
        plan[0]=(plan[0]+sigma*noise*agent.fm.a_std).clamp(-1,1);selected.append(plan)
    for variant in ('cem','sqp'):
        agent.variant=variant;agent.wrist_offset.zero_();agent.feedback=None
        agent.search_generator.manual_seed(seed+17)
        plan,_=agent.refine(ctx[-1],goal,raw[0]);selected.append(plan)
    # Search a bounded policy proposal pool with one-block epistemic heuristic.
    normalized=(raw[8:,0]-agent.fm.a_mean)/agent.fm.a_std.clamp_min(.01)
    disagreement=ensemble.disagreement(ctx[-1].expand(32,-1),normalized.flatten(1))
    for i in disagreement.topk(2).indices:selected.append(raw[8+int(i)].clone())
    result=torch.stack(selected)
    assert result.shape==(16,16,5,25) and torch.isfinite(result).all() and result.abs().max()<=1
    normalized=(result[:,0]-agent.fm.a_mean)/agent.fm.a_std.clamp_min(.01)
    return result,ensemble.disagreement(ctx[-1].expand(16,-1),normalized.flatten(1))


def collect_anchor(agent,ensemble,sim,states,entry,offset,preflight=False):
    frames=[]
    for delta in (10,5,0):
        restore_env(sim,states,offset*5-delta);frames.append(tile(sim))
    ctx=encode(agent,np.stack(frames));saved=snapshot(sim)
    # Curriculum image from this TRAIN/VAL scene,not any benchmark goal.
    restore_env(sim,states,(offset+16)*5);goal=encode(agent,tile(sim)[None])[0];restore(sim,saved)
    plans,uncertainty=candidates(agent,ensemble,ctx,goal,937+int(entry['scene_seed'])*1000+offset)
    raw=plans.cpu().numpy();shots=[];counts=[];centers=[];endpoint_states=[]
    for plan in raw:
        restore(sim,saved)
        for block in plan:
            for action in block:sim.step(action)
            assert sim.elapsed_steps==saved['elapsed']+5*(len(shots)%16+1)
            shots.append(tile(sim));row=sim.history[-1]
            counts.append(int(tower(row,(sim.config.goal_x,sim.config.goal_y),sim.config.goal_half_width)[0].sum()))
            centers.append(np.asarray(row['object_pose'])[:,:3].copy())
        endpoint_states.append(sim.data.qpos.copy())
    target=encode(agent,np.stack(shots)).reshape(16,16,768)
    if preflight:
        restore(sim,saved)
        for block in raw[0]:
            for action in block:sim.step(action)
        error=float(np.max(np.abs(sim.data.qpos-endpoint_states[0])))
        repeated_frame=tile(sim)
        repeat=encode(agent,repeated_frame[None])[0]
        latent_error=float((repeat-target[0,-1]).abs().max())
        pixel_error=int(np.max(np.abs(repeated_frame.astype(np.int16)-shots[15].astype(np.int16))))
        write(RUN/'preflight_diagnostics.json',dict(physical_qpos_max_error=error,
            repeated_rgb_max_pixel_error=pixel_error,repeated_image_latent_max_error=latent_error,
            repeated_image_latent_mse=float((repeat-target[0,-1]).square().mean()),
            actual_full_candidate_rollouts=16,blocks_per_candidate=16,scored_benchmark_episodes=0))
        assert pixel_error==0,'Repeated physical state produced different pixels'
        assert error<1e-10,'Repeated integration state produced different physics'
        # Identical RGB encoded in batches32and1 differs by2.49e-5(max),
        # 5.26e-11(MSE) on the actual FP32DINO path. Keep physical/pixel checks
        # exact,and distinguish documented kernel roundoff from a restore bug.
        torch.testing.assert_close(repeat,target[0,-1],atol=5e-5,rtol=1e-5)
        assert float((repeat-target[0,-1]).square().mean())<1e-8
        restore(sim,saved)
        assert len(sim.history)==len(saved['history']) and sim.elapsed_steps==saved['elapsed']
        write(RUN/'preflight.json',dict(passed=True,scored_benchmark_episodes=0,physical_replay_qpos_error=error,
            repeated_image_latent_max_error=latent_error,full16candidate_x16block_restore_checked=True,
            repeated_rgb_max_pixel_error=pixel_error,latent_fp32_absolute_tolerance=5e-5,
            latent_fp32_relative_tolerance=1e-5,repeated_image_latent_mse=float((repeat-target[0,-1]).square().mean()),
            complete_history_targets_clock_restored=True,executed_actions_saved_after_clip=True,
            views=['front','side'],benchmark_scene_excluded=True))
    values=dict(ctx=ctx.cpu().numpy().astype(np.float16),goal=goal.cpu().numpy().astype(np.float16),
        native=raw.astype(np.float32),target=target.cpu().numpy().astype(np.float16),
        counts=np.array(counts,np.uint8).reshape(16,16),centers=np.array(centers,np.float32).reshape(16,16,4,3),
        acquisition=uncertainty.cpu().numpy(),scene_seed=np.int64(entry['scene_seed']),offset=np.int32(offset),
        source_episode=np.array(entry['episode_id']),initial_integration_state=saved['state'])
    restore(sim,saved);return values


def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--episode-task',type=int);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);check_sources()
    if not a.preflight:assert json.loads((RUN/'preflight.json').read_text())['passed']
    spec=json.loads((RUN/'acquisition.json').read_text());entries={e['episode_id']:e for e in spec['episodes'] if e['shard']==a.shard}
    assert len(entries)==115
    if a.episode_task is not None:
        entry=spec['episodes'][a.episode_task];assert entry['shard']==a.shard
        entries={entry['episode_id']:entry}
    if a.preflight:entries={next(k for k,v in entries.items() if v['split']=='train'):next(v for v in entries.values() if v['split']=='train')}
    agent=Agent(BASE,'sqp');ensemble,info=load_ensemble()
    assert info['config']['encoder_sha256']==json.loads((BASE/'manifest.json').read_text())['files']['encoder.pt']
    meta={};completed=0
    with tarfile.open(ROOT/f'dataset/bc-noise-4cube-20k/episodes-{a.shard:05d}-of-00040.tar') as archive:
        for member in archive:
            parts=member.name.split('/');eid=parts[-2] if len(parts)>1 else ''
            if eid not in entries:continue
            if member.name.endswith('/metadata.json'):meta[eid]=json.load(archive.extractfile(member));continue
            if not member.name.endswith('/privileged.npz'):continue
            entry=entries[eid];metadata=meta.pop(eid)
            sim=VariedBoxEnv(config=scene_config(metadata),resolution=128)
            try:
                assert sha_xml(sim.xml)==metadata['mjcf_sha256']
                with np.load(io.BytesIO(archive.extractfile(member).read())) as f:states=f['integration_state']
                for j,offset in enumerate(entry['offsets']):
                    path=RUN/'data'/entry['split']/f'{eid}-a{j}.npz';path.parent.mkdir(parents=True,exist_ok=True)
                    if path.exists():
                        with np.load(path) as f:
                            assert f['native'].shape==(16,16,5,25) and int(f['scene_seed'])==entry['scene_seed'] and int(f['offset'])==offset
                        completed+=1;continue
                    values=collect_anchor(agent,ensemble,sim,states,entry,offset,a.preflight)
                    temporary=path.with_suffix('.partial')
                    with temporary.open('wb') as f:np.savez(f,**values)
                    temporary.replace(path);completed+=1
                    print(json.dumps(dict(episode_id=eid,split=entry['split'],anchor=j,offset=offset,completed=completed)),flush=True)
                    if a.preflight:return
            finally:sim.close()
    assert completed==4*len(entries)
    name=f'episode{a.episode_task:04d}.json' if a.episode_task is not None else f'shard{a.shard:02d}.json'
    write(RUN/'collection'/name,dict(complete=True,anchor_states=completed,shard=a.shard,episode_task=a.episode_task))


def sha_xml(xml):
    import hashlib
    return hashlib.sha256(xml.encode()).hexdigest()


if __name__=='__main__':main()

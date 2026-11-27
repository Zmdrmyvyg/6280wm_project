"""Full-data goal-conditioned FM fine-tuning;max100epochs with early stop."""
import argparse,copy,fcntl,json,math,os,time
from pathlib import Path
import torch
from assignment.training.training.policy import load_policy
from assignment.training.training.jepa import amp_dtype,autocast
from stack_fourier.early_stop import EarlyStopping
from model import GoalPolicy
from data import GoalData,sha


def atomic_json(path,value):
    temporary=path.with_suffix('.partial');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def atomic_torch(path,value):
    temporary=path.with_suffix('.partial');torch.save(value,temporary);temporary.replace(path)


@torch.no_grad()
def evaluate(model,baseline,data,batch,dtype):
    model.eval();generator=torch.Generator(device='cuda').manual_seed(321)
    other=torch.Generator(device='cuda')
    order=data.val_anchors[torch.randperm(len(data.val_anchors),device='cuda',generator=generator)]
    total=0.;sums=[0.,0.,0.]
    for start in range(0,len(order),batch):
        z,goal,remaining,actions,mask=data.batch(order[start:start+batch],generator)
        state=generator.get_state();tokens=int(mask.sum())
        with autocast(dtype):
            real=model.loss(z,goal,remaining,actions,mask,generator)
            other.set_state(state)
            shuffled=model.loss(z,goal.roll(1,0),remaining,actions,mask,other)
            other.set_state(state)
            ordinary=baseline.loss(z,actions,mask,other)
        for i,loss in enumerate((real,shuffled,ordinary)):sums[i]+=float(loss)*tokens
        total+=tokens
    model.train()
    assert total>0 and all(math.isfinite(v) for v in sums)
    return dict(loss=sums[0]/total,shuffled_goal_loss=sums[1]/total,
        frozen_old_fm_loss=sums[2]/total,anchors=len(order),valid_action_tokens=int(total),
        limitation='Predictive loss,not a closed-loop task score;all eligible validation anchors used.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-seconds',type=float,default=9000)
    args=parser.parse_args()
    root=Path(os.environ['STACK_ROOT']);code=Path(__file__).parent
    run=root/'runs/goal_fm_20261127';run.mkdir(parents=True,exist_ok=True)
    lock=(run/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (run/'completion.json').exists():return
    for name in ('initialization_gate.json','data_audit.json','throughput.json'):
        proof=json.loads((run/name).read_text());assert proof['passed']
        for source,digest in proof['source_sha256'].items():assert sha(code/source)==digest,(name,source)
    source=root/'runs/active_wm_20261125/eval_candidate/snapshots/policy.pt'
    assert sha(source)=='66af702eb0c0541e571d40593695edc62d041f10383b1baf5386f61eb3e522dd'
    torch.manual_seed(42)
    backbone,info=load_policy(source,'cuda')
    baseline=copy.deepcopy(backbone).eval().requires_grad_(False)
    model=GoalPolicy(backbone).cuda().train()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    dataset=GoalData(info['args']['cache'],info['latents'])
    batch=1024;per_epoch=math.ceil(len(dataset.train_anchors)/batch);steps=100*per_epoch
    dtype=amp_dtype(training=True)
    decay=[];other=[]
    for name,p in model.named_parameters():
        (decay if p.ndim>=2 and name!='backbone.pos' else other).append(p)
    optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.01),dict(params=other,weight_decay=0.)],
        lr=3e-4,betas=(.9,.95),fused=True)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1.,(s+1)/2000)*.5*(1+math.cos(math.pi*min(1.,s/steps))))
    generator=torch.Generator(device='cuda').manual_seed(42)
    early=EarlyStopping(patience=5,min_steps=max(50000,per_epoch),min_relative_delta=.001)
    manifest=dict(kind='goal_conditioned_fm',initial_policy_sha256=sha(source),
        source_sha256={p.name:sha(p) for p in code.iterdir() if p.suffix in ('.py','.slurm')},
        proof_sha256={name:sha(run/name) for name in ('initialization_gate.json','data_audit.json','throughput.json')},
        batch=batch,lr=3e-4,epochs=100,steps=steps,steps_per_epoch=per_epoch,seed=42,
        goal_offset_blocks=[1,16],warmup=2000,ema=.999,weight_decay=.01,
        train_anchors=len(dataset.train_anchors),val_anchors=len(dataset.val_anchors),
        encoder_sha256=info['encoder_sha256'],loss='unchanged masked flow-matching velocity MSE',
        train_order='all eligible anchors exactly once per epoch;fresh permutation;no dropped tail',
        selection='minimum EMA loss over all eligible validation anchors;never benchmark',
        policy_new_architecture='zero-initialized goal/deadline residual on old FM context;all policy parameters trainable')
    if (run/'training_manifest.json').exists():assert json.loads((run/'training_manifest.json').read_text())==manifest
    else:atomic_json(run/'training_manifest.json',manifest)
    step=0;cursor=0;order=None
    if (run/'last-training.pt').exists():
        state=torch.load(run/'last-training.pt',map_location='cuda',weights_only=False)
        assert state['manifest']==manifest
        model.load_state_dict(state['model']);ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        generator.set_state(state['generator'].cpu());torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        early=EarlyStopping.from_state_dict(state['early'])
        step=state['step'];cursor=state['cursor'];order=state['order'].cuda()
        del state
    def save():
        atomic_torch(run/'last-training.pt',dict(manifest=manifest,step=step,cursor=cursor,order=order,
            model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),generator=generator.get_state(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),early=early.state_dict()))
    def best(validation):
        atomic_torch(run/'best-policy.pt',dict(kind='goal_conditioned_fm',state_dict=ema.state_dict(),
            config=vars(ema.cfg),info=dict(info,goal_conditioned=True,step=step,validation=validation),
            training_manifest_sha256=sha(run/'training_manifest.json')))
    started=time.monotonic();last=started;losses=[]
    print(json.dumps(dict(stage='training_start',step=step,maximum_steps=steps,manifest=manifest)),flush=True)
    with (run/'train-log.jsonl').open('a') as log:
        while step<steps and not early.should_stop:
            if order is None or cursor>=len(order):
                order=dataset.train_anchors[torch.randperm(len(dataset.train_anchors),device='cuda',generator=generator)]
                cursor=0
            anchors=order[cursor:cursor+batch];cursor+=len(anchors)
            z,goal,remaining,actions,mask=dataset.batch(anchors,generator)
            with autocast(dtype):loss=model.loss(z,goal,remaining,actions,mask,generator)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();scheduler.step();step+=1
            with torch.no_grad():
                decay=min(.999,(1+step)/(10+step))
                for e,p in zip(ema.parameters(),model.parameters()):e.lerp_(p,1-decay)
            losses.append(float(loss))
            if step%100==0 or step==steps:
                row=dict(step=step,epochs=step/per_epoch,loss=sum(losses)/len(losses),
                    grad_norm=float(gradient),lr=scheduler.get_last_lr()[0],
                    steps_per_s=len(losses)/(time.monotonic()-last))
                if step%5000==0 or step==steps:
                    row['validation']=evaluate(ema,baseline,dataset,batch,dtype)
                    decision=early.update(step,row['validation']['loss'])
                    if decision['new_best']:best(row['validation'])
                    row['early']=early.state_dict()
                log.write(json.dumps(row)+'\n');log.flush()
                atomic_json(run/'status.json',row);print(json.dumps(row),flush=True)
                losses=[];last=time.monotonic()
            if step%1000==0 or step==steps or early.should_stop:save()
            if step%100==0 and time.monotonic()-started>=args.run_seconds and not early.should_stop and step<steps:
                save();atomic_json(run/'resume_required.json',dict(step=step));return
    save()
    assert (run/'best-policy.pt').exists()
    atomic_json(run/'completion.json',dict(complete=True,step=step,epochs=step/per_epoch,
        early_stopped=early.should_stop,selected_best_step=early.best_step,best_val_loss=early.best_score,
        selected_policy_sha256=sha(run/'best-policy.pt'),closed_loop_evaluation_complete=False,
        goal_mean2_achieved=False))


if __name__=='__main__':
    torch.set_num_threads(8)
    main()

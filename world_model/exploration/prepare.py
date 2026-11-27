"""Select the full acquisition budget before observing new rollout outcomes."""
import json
import numpy as np
from common import ROOT,RUN,BASE,index,write,sha


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    source=index()
    with np.load(BASE/'snapshots/goals.npz') as f:benchmark=set(int(s) for s in f['seeds'])
    by_shard={i:[] for i in range(40)}
    for position,e in enumerate(source['episodes']):by_shard[position//500].append(e)
    episodes=[]
    for shard,group in by_shard.items():
        assert len(group)==500
        for split,number in [('train',100),('val',10),('test',5)]:
            eligible=[e for e in group if e['split']==split and e['control_steps']>=200 and int(e['scene_seed']) not in benchmark]
            rng=np.random.default_rng(937+shard+(1000 if split=='val' else 0))
            assert len(eligible)>=number
            for j in rng.permutation(len(eligible))[:number]:
                e=eligible[int(j)];limit=min(e['length']-17,e['control_steps']//5-16)
                offsets=np.rint(np.linspace(2,limit,4)).astype(int).tolist()
                assert len(set(offsets))==4 and max(offsets)+16<e['length']
                episodes.append(dict(episode_id=e['episode_id'],scene_seed=e['scene_seed'],split=split,shard=shard,offsets=offsets))
    assert sum(e['split']=='train' for e in episodes)==4000
    assert sum(e['split']=='val' for e in episodes)==400
    assert sum(e['split']=='test' for e in episodes)==200
    assert len({e['scene_seed'] for e in episodes})==4600
    assert not {e['scene_seed'] for e in episodes}&benchmark
    acquisition=dict(episodes=episodes,train_scenes=4000,val_scenes=400,test_scenes=200,anchors_per_scene=4,
        train_anchor_states=16000,val_anchor_states=1600,test_anchor_states=800,candidates_per_state=16,blocks_per_candidate=16,
        action_block_native_steps=5,primitive_dt_s=.1,views=['front','side'],encoder_frozen=True,
        scene_selection='fixed937 hash RNG within40source shards;official scene-level train/val split;exclude all300benchmark scenes',
        state_source='restore four time-stratified recorded states per scene;execute new FM/planner/perturbed/disagreement candidates',
        candidate_composition=dict(policy=8,local_perturbation=4,planner=2,disagreement=2),
        source_index_sha256=sha(ROOT/'dataset/derived/jepa-cache-4cube-20k/index.json'),benchmark_seeds=sorted(benchmark))
    p=RUN/'acquisition.json'
    if p.exists():assert json.loads(p.read_text())==acquisition
    else:write(p,acquisition)
    print(json.dumps({k:v for k,v in acquisition.items() if k not in ('episodes','benchmark_seeds')}))


if __name__=='__main__':main()

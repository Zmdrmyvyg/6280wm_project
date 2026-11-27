"""Require every planned acquisition state before admitting the dataset to training."""
import json
import numpy as np
from common import RUN,write,sha,check_sources


def main():
    check_sources();spec=json.loads((RUN/'acquisition.json').read_text());out=RUN/'packed';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    provenance={}
    for split,n in [('train',16000),('val',1600),('test',800)]:
        shapes=dict(ctx=((n,3,768),np.float16),goal=((n,768),np.float16),native=((n,16,16,5,25),np.float32),
            target=((n,16,16,768),np.float16),counts=((n,16,16),np.uint8),
            centers=((n,16,16,4,3),np.float32),acquisition=((n,16),np.float32))
        arrays={k:np.lib.format.open_memmap(out/f'{split}-{k}.npy',mode='w+',dtype=dtype,shape=shape) for k,(shape,dtype) in shapes.items()}
        rows=[]
        for e in spec['episodes']:
            if e['split']!=split:continue
            for j,offset in enumerate(e['offsets']):
                path=RUN/'data'/split/f"{e['episode_id']}-a{j}.npz"
                with np.load(path) as f:
                    assert int(f['scene_seed'])==e['scene_seed'] and int(f['offset'])==offset
                    for k,array in arrays.items():
                        value=f[k];assert value.shape==array.shape[1:] and np.isfinite(value).all()
                        array[len(rows)]=value
                    assert np.max(np.abs(f['native']))<=1 and np.max(f['counts'])<=4
                rows.append(dict(episode_id=e['episode_id'],scene_seed=e['scene_seed'],offset=offset,path=str(path.relative_to(RUN)),sha256=sha(path)))
        assert len(rows)==n
        for array in arrays.values():array.flush()
        provenance[split]=rows
    write(out/'provenance.json',provenance)
    write(out/'complete.json',dict(complete=True,train_states=16000,val_states=1600,test_states=800,train_candidate_trajectories=256000,
        val_candidate_trajectories=25600,test_candidate_trajectories=12800,all16branches_retained_including_failed_grasps_and_falls=True,
        acquisition_sha256=sha(RUN/'acquisition.json'),provenance_sha256=sha(out/'provenance.json')))


if __name__=='__main__':main()

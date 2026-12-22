"""Fixed CPU-only DDPG and exact segment-boundary checkpoint custody."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,math,random,tempfile
import numpy as np
import torch
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv
import plant94 as p

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
P=p.P
BUDGET=12000
TOTAL=48000
HP=dict(buffer_size=32000,batch_size=96,learning_rate=.0004,gamma=.985,tau=.005,learning_starts=1000,
        train_freq=1,gradient_steps=1,policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
EXPLORATION=.10
OPT_NAMES=('model.zip','replay.pkl','rng.pt','meta.json')

def jsonsave(path,v):
    path.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def noise():
    return NormalActionNoise(mean=np.zeros(1),sigma=np.array([EXPLORATION],dtype=float))
def env_make(cases,fits,segment,seed,budget):
    e=p.TrainEnv(cases,fits,segment,budget)
    e.action_space.seed(seed+131*segment)
    return e
def init(cases,fits,seed,segment=0,budget=BUDGET,override=None):
    e=env_make(cases,fits,segment,seed,budget)
    HP0=HP if override is None else HP|override
    model=DDPG('MlpPolicy',e,seed=seed,action_noise=noise(),
        replay_buffer_kwargs={'handle_timeout_termination':True},**HP0)
    return model,e
def snapshot_rng():
    return {'numpy':np.random.get_state(),'python':random.getstate(),'torch':torch.get_rng_state()}
def restore_rng(state):
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])

def tree_hash(model):
    a=hashlib.sha256()
    for name,value in sorted(model.policy.state_dict().items()):
        z=value.detach().cpu().contiguous().numpy()
        a.update(name.encode());a.update(str(z.shape).encode());a.update(z.dtype.str.encode());a.update(z.tobytes())
    for name,optimizer in (('actor',model.actor.optimizer),('critic',model.critic.optimizer)):
        sets=optimizer.state_dict()['state']
        for k,r in sorted(sets.items()):
            for n,v in sorted(r.items()):
                a.update((name+str(k)+n).encode())
                if torch.is_tensor(v):a.update(v.detach().cpu().contiguous().numpy().tobytes())
                else:a.update(str(v).encode())
    return a.hexdigest()
def buffer_hash(R):
    a=hashlib.sha256()
    a.update(f"{R.pos}:{int(R.full)}".encode())
    limit=R.buffer_size if R.full else R.pos
    for n in ('observations','next_observations','actions','rewards','dones','timeouts'):
        ar=np.ascontiguousarray(getattr(R,n)[:limit])
        a.update(n.encode()); a.update(str(ar.shape).encode());a.update(ar.dtype.str.encode());a.update(ar.tobytes())
    return a.hexdigest()
def boundary_snapshot(model,e,target,seed,segment,metadata):
    final=e.final
    assert final['closed_step_count']==e.budget and model.num_timesteps==metadata['timesteps_end']
    replay=model.replay_buffer
    i=(replay.pos-1)%replay.buffer_size
    assert bool(replay.dones[i,0])
    assert bool(replay.timeouts[i,0])==(not final['physical_termination'])
    t=np.ascontiguousarray(replay.next_observations[i,0])
    assert hashlib.sha256(t.tobytes()).hexdigest()==final['terminal_obs_sha']
    # Environment transition has ended, and DummyVecEnv reset is never carried across the planned next segment.
    state=snapshot_rng()
    M=metadata|dict(seed=seed,segment_index=segment,policy_weight_and_optimizer_sha256=tree_hash(model),
        replay_filled_buffers_sha256=buffer_hash(replay),boundary=e.final,boundary_env_history_reset_on_new_segment=True,
        strata_episodes=dict(e.strata_counts),termination_counts=dict(e.termination_counts),
        snapshot_boundary_action_space_RNG=e.action_space.np_random.bit_generator.state,
        python_numpy_torch_rng_archived=True,replay_buffer_timeout_mask=True)
    stage_dir=P/'tmp';stage_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage_dir) as root:
        path=Path(root)
        model.save(path/'model.zip')
        # This is our own private runtime serialization, read only from exact approved SHA.
        model.save_replay_buffer(path/'replay.pkl')
        torch.save(state,path/'rng.pt')
        jsonsave(path/'meta.json',M)
        dest=target.with_suffix('.partial')
        assert not target.exists() and not dest.exists()
        with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=5) as zip:
            for n in OPT_NAMES:zip.write(path/n,n)
        with ZipFile(dest) as zip:
            assert zip.testzip() is None and set(zip.namelist())==set(OPT_NAMES)
        assert dest.stat().st_size<10_000_000, dest.stat().st_size
        os.replace(dest,target)
    return M

def resumed(cases,fits,seed,segment,previous,pinned_sha,expected_old_budget=BUDGET,budget=BUDGET):
    """Exact owner-produced checkpoint. No path or pickle from unverified sources."""
    assert sha(previous)==pinned_sha
    e=env_make(cases,fits,segment,seed,budget)
    with tempfile.TemporaryDirectory(dir=P/'tmp') as root:
        path=Path(root)
        with ZipFile(previous) as a:
            assert set(a.namelist())==set(OPT_NAMES) and a.testzip() is None
            for n in OPT_NAMES:(path/n).write_bytes(a.read(n))
        meta=json.loads((path/'meta.json').read_text())
        model=DDPG.load(path/'model.zip',env=e,device='cpu',force_reset=True)
        model.load_replay_buffer(path/'replay.pkl')
        model.action_noise=noise()
        state=torch.load(path/'rng.pt',map_location='cpu',weights_only=False)
    assert meta['seed']==seed and meta['segment_index']+1==segment
    assert model.num_timesteps==expected_old_budget*segment==meta['timesteps_end']
    assert meta['policy_weight_and_optimizer_sha256']==tree_hash(model)
    assert meta['replay_filled_buffers_sha256']==buffer_hash(model.replay_buffer)
    restore_rng(state)
    return model,e
def meta_for(model_file,pinned_sha):
    assert sha(model_file)==pinned_sha
    with ZipFile(model_file) as a:
        assert set(a.namelist())==set(OPT_NAMES)
        return json.loads(a.read('meta.json'))
def actor(model_file,pinned_sha):
    assert sha(model_file)==pinned_sha
    with ZipFile(model_file) as a:
        assert set(a.namelist())==set(OPT_NAMES)
        # Prediction reads model only; the private replay data is not loaded by evaluation.
        from io import BytesIO
        return DDPG.load(BytesIO(a.read('model.zip')),device='cpu')
def train_chunk(cases,fits,seed,segment,target,metadata,prior_checkpoint=None,prior_sha=None):
    p.bind()
    if segment==0:
        model,e=init(cases,fits,seed)
    else:
        model,e=resumed(cases,fits,seed,segment,prior_checkpoint,prior_sha)
    start=model.num_timesteps;assert start==segment*BUDGET
    print('R94_ACTUAL_TRAIN_START',seed,segment,start,start+BUDGET,flush=True)
    model.learn(total_timesteps=BUDGET,reset_num_timesteps=False,progress_bar=False)
    assert model.num_timesteps==start+BUDGET
    out=boundary_snapshot(model,e,target,seed,segment,metadata|{'timesteps_start':start,'timesteps_end':model.num_timesteps})
    print('R94_DURABLE_READY',seed,segment,out['timesteps_end'],target.name,target.stat().st_size,sha(target),flush=True)
    return out

def qualification_checkpoint(cases,fits):
    """Independent tiny fixture: same boundary restore vs in-memory baseline, not a study seed."""
    p.bind()
    seed=948001;batch=24
    model,e=init(cases,fits,seed,budget=batch,override={'batch_size':16,'learning_starts':8,'buffer_size':96})
    model.learn(total_timesteps=batch,reset_num_timesteps=False,progress_bar=False)
    with tempfile.TemporaryDirectory(dir=P/'tmp') as root:
        target=Path(root)/'fixture-checkpoint.zip'
        actual=boundary_snapshot(model,e,target,seed,0,{'timesteps_end':batch,'fixture_only':True})
        st=snapshot_rng()
        # Clone from the boundary while holding Torch/NumPy random state constant.
        resumed_m,ee=resumed(cases,fits,seed,1,target,sha(target),expected_old_budget=batch,budget=batch)
        e2=env_make(cases,fits,1,seed,batch)
        model.set_env(e2,force_reset=True)
        restore_rng(st)
        model.learn(total_timesteps=batch,reset_num_timesteps=False,progress_bar=False)
        restore_rng(st)
        resumed_m.learn(total_timesteps=batch,reset_num_timesteps=False,progress_bar=False)
        assert e2.final==ee.final and model.num_timesteps==resumed_m.num_timesteps==2*batch
        H1=tree_hash(model);H2=tree_hash(resumed_m)
        B1=buffer_hash(model.replay_buffer);B2=buffer_hash(resumed_m.replay_buffer)
        assert H1==H2 and B1==B2,(H1,H2,B1,B2)
        return dict(fixture_only=True,boundary_timeout_and_terminal_observation_proven=actual['replay_buffer_timeout_mask'],
                    two_segment_timesteps=2*batch,checkpoint_restore_exact_policy_optimizer=H1,
                    checkpoint_restore_exact_replay_transition_hash=B1,no_holdout_input=True)

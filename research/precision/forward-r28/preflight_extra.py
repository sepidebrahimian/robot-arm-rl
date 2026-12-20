from pathlib import Path
import sys,json,numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv
from r28 import CyclicEnv,SEEDS,ARMS,actor_sha,model
cfg=Path(sys.argv[1]);out=Path(sys.argv[2])
for z,expected in [([0,0,9.,0],1),([0,0,0.,0],0)]:
 for arm in ARMS:
  e=CyclicEnv(cfg,28101,arm);v=DummyVecEnv([lambda:e]);v.set_options({'state':z,'decision_count':199})
  old=v.reset();obs,reward,done,infos=v.step(np.zeros((1,2),dtype=np.float32))
  bo=ReplayBuffer(2,e.observation_space,e.action_space,device='cpu',n_envs=1,handle_timeout_termination=True)
  bo.add(old,np.array([infos[0]['terminal_observation']]),np.zeros((1,2),dtype=np.float32),reward,done,infos)
  assert bo._get_samples(np.array([0])).dones.item()==expected
settings=json.loads(cfg.read_text())['training']
for seed in SEEDS:
 nn=[model(m,cfg,seed,settings,out/f'preflight-{seed}-{m}') for m in ARMS]
 assert actor_sha(nn[0])==actor_sha(nn[1])
 for j in range(20):
  z=[v.env.envs[0].unwrapped.reset()[0] for v in nn]
  np.testing.assert_array_equal(*z)
print('Preflight: actual SB3 replay done masks identical on failure and timeout, including genuine failure on final allowed decision. Initial actor hashes and first 20 reset observations pairwise identical across three fresh seed pairs.')

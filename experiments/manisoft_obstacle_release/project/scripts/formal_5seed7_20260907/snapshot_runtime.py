"""Archive imported task code and audit data boundaries before the formal launch."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import torch
import train_formal as run

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);cli=p.parse_args();root=cli.root
task=argparse.Namespace(method='Cal-RLPD-KMPC',seed=20260851,dataset=root/'data/mixed_success025_failure135.npz',
    prior=root/'data/uff_prior.json',output=root/'unused_snapshot',offline_updates=10000,online_steps=12000,smoke=False)
args,data,agent,_=run.initialize(task)
assert run.digest(run.core.reward_definition.__file__)==run.digest(Path(__file__).with_name('formal_reward_v9.py'))
ends=np.r_[np.flatnonzero(np.diff(data.data.episode_id))+1,len(data.data)]-1
assert len(ends)==160 and np.all(data.arrays['discount'][ends]==0)
assert len(data.data)==128631
env=run.make_env()
try:env.reset(seed=0)
finally:env.close()
project=run.core.PROJECT.resolve();sources={}
for module in list(sys.modules.values()):
    value=getattr(module,'__file__',None)
    if value:
        path=Path(value).resolve()
        if path.suffix=='.py' and path.is_file() and path.is_relative_to(project):sources[str(path)]=run.digest(path)
with tarfile.open(root/'runtime_task_sources.tar.gz','w:gz') as archive:
    for name in sorted(sources):archive.add(name,arcname=str(Path(name).relative_to(project)))
model=Path(agent.template['koopman']['path'])
result=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,
    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),cpu_threads=torch.get_num_threads(),
    imported_project_sources=sources,archive_sha256=run.digest(root/'runtime_task_sources.tar.gz'),
    koopman=dict(path=str(model),sha256=run.digest(model)),
    template=dict(path=str(run.core.baseline.SOURCE),sha256=run.digest(run.core.baseline.SOURCE)),
    dataset=dict(episodes=160,transitions=len(data.data),success_BC_eligible=len(data.success),
        early_success_BC_eligible=len(data.early_success),all_episode_end_discounts_zero=True),
    actual_reward_module=run.core.reward_definition.__file__,source_hashes={n:run.digest(Path(__file__).with_name(n)) for n in run.BUNDLE})
(root/'runtime_manifest.json').write_text(json.dumps(result,indent=2))
(root/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
print(json.dumps({k:v for k,v in result.items() if k!='imported_project_sources'},indent=2))

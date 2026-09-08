"""Execute the frozen offline loop unchanged, evaluate20 scenes, stop before online."""
import inspect
from pathlib import Path
import train_multiseed as runner
base=runner.base
source=inspect.getsource(base.main)
assert source.count('assert len(scenes)==40')==1
assert source.count('    agent.set_online_lr()')==1
source=source.replace('assert len(scenes)==40','assert len(scenes)==20')
source=source.replace('    agent.set_online_lr()', '''    (output/'offline_completed.json').write_text(json.dumps(dict(method=cli.method,seed=cli.seed,offline_updates=10000,online_steps=0)))
    return
    agent.set_online_lr()''')
exec(compile(source,str(Path(__file__).resolve()),'exec'),base.__dict__)
if __name__=='__main__':base.main()

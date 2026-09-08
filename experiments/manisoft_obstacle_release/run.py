"""Portable path adapter for the unchanged, hash-checked formal training code."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['offline', 'online'])
    parser.add_argument('--assets', type=Path, required=True,
                        help='Extracted archive assets directory')
    parser.add_argument('--backend', type=Path, required=True,
                        help='ManiSoft source directory with third_party')
    args, forwarded = parser.parse_known_args()
    project = Path(__file__).resolve().parent / 'project'
    backend = args.backend.resolve()
    assets = args.assets.resolve()
    os.environ['MANISOFT_PUSH_PROJECT'] = str(project)
    os.environ['ACMPC_MAIN_REPO'] = str(project)
    for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ.setdefault(name, '4')
    formal = project / 'scripts/formal_5seed7_20260907'
    online = project / 'scripts/formal20k_20260907'
    sys.path[:0] = [str(online), str(formal), str(project / 'scripts'), str(project),
                   str(backend), str(backend / 'third_party/pyelastica'),
                   str(backend / 'third_party/liegroups')]
    import torch
    import train_obstacle_kmpc_supervised as baseline
    # Only the template's asset path changes. Actor weights are reset by CoreAgent.
    template = torch.load(assets / 'actor_template.pt', map_location='cpu', weights_only=False)
    template['koopman']['path'] = str(assets / 'koopman.pt')
    import tempfile
    with tempfile.TemporaryDirectory(prefix='manisoft_template_') as temporary:
        baseline.SOURCE = Path(temporary) / 'template.pt'
        torch.save(template, baseline.SOURCE)
        baseline.SCENARIO = project / 'configs/manisoft_obstacle_push_rewardfix_objprog1000_collisionneg10.yaml'
        entry = online / ('offline_only.py' if args.phase == 'offline' else 'train_multiseed.py')
        sys.argv = [str(entry), *forwarded]
        runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()

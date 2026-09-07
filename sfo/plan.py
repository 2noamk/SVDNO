"""Emit scheduler-independent argument lists; never submit cluster jobs."""

import argparse
import json
from pathlib import Path


def plan(suite, data_root, run_root, variants, seeds):
    root=Path(__file__).resolve().parents[1]
    sources=json.loads((root/'configs/datasets.json').read_text())['datasets']
    jobs=[]
    for config in sorted((root/'configs'/suite).glob('*.json')):
        cfg=json.loads(config.read_text())
        source=sources[cfg['source_id']]
        data=Path(data_root) if source['provider']=='The Well' else Path(data_root)/source['filename']
        for variant in variants:
            if variant=='legacy' and len(cfg['data']['target_shape'])==3:
                continue
            for seed in seeds:
                output=Path(run_root)/cfg['name']/variant/f'seed_{seed}'
                args=['python','-m','sfo.train','--config',str(config),'--data-path',str(data),
                      '--output',str(output),'--seed',str(seed),'--device','cuda','--variant',variant]
                jobs.append({'dataset':cfg['name'],'variant':variant,'seed':seed,'argv':args,
                             'preflight_argv':args+['--dry-run'],'status':'not_submitted'})
    return {'suite':suite,'jobs':jobs,'note':'Paths are local placeholders to remap to the cluster checkout. Run source verification and real-data preflight first; this command does not launch anything.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['paper','additional'],required=True)
    p.add_argument('--data-root',required=True);p.add_argument('--run-root',required=True)
    p.add_argument('--variants',nargs='+',choices=['sfo','radial','legacy','fno'],default=['sfo'])
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(10)))
    a=p.parse_args();print(json.dumps(plan(a.suite,a.data_root,a.run_root,a.variants,a.seeds),indent=2))


if __name__=='__main__':
    main()

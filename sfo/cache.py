"""Verified preprocessing cache for repeated experiments on shared storage.

Only slices/averages the supplied data through the canonical loader. It never
generates PDE solutions, changes splits, or fits statistics on held-out data.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import open_dataset


def cache_identity(dataset, config):
    value = {'data':dataset.metadata, 'config':config,
             'loader_sha256':hashlib.sha256(Path(__file__).with_name('data.py').read_bytes()).hexdigest(),
             'cache_version':1}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def file_hash(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024**2), b''):
            md5.update(block)
            sha.update(block)
    return {'md5':md5.hexdigest(),'sha256':sha.hexdigest()}


def prepare_cache(path, config, root, expected_md5=None):
    source = open_dataset(path, config)
    key = cache_identity(source,config)
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    destination = root/key
    if destination.exists():
        cached = load_cache(path,config,root)
        if expected_md5 and cached.record['source_hash']['md5'] != expected_md5:
            raise ValueError('Existing cache source hash differs from the expected source')
        return destination
    temporary = root/(key+'.partial')
    temporary.mkdir()  # An interrupted writer must be inspected before removal.
    tic = time.monotonic()
    source_hash = file_hash(path)
    if expected_md5 and source_hash['md5'] != expected_md5:
        raise ValueError(f'Source MD5 mismatch: {path}; do not use this cache')
    x0,y0 = source[0]
    x = np.lib.format.open_memmap(temporary/'x.npy',mode='w+',dtype=np.float32,shape=(len(source),*x0.shape))
    y = np.lib.format.open_memmap(temporary/'y.npy',mode='w+',dtype=np.float32,shape=(len(source),*y0.shape))
    hx,hy = hashlib.sha256(),hashlib.sha256()
    for i in range(len(source)):
        xi,yi = source[i]
        x[i],y[i] = xi.numpy(),yi.numpy()
        hx.update(xi.numpy().tobytes());hy.update(yi.numpy().tobytes())
        if i % 500 == 0:
            print(json.dumps({'cache_source':Path(path).name,'prepared':i,'total':len(source)}),flush=True)
    x.flush();y.flush()
    np.save(temporary/'coordinates.npy',source.coordinates.numpy())
    attributes = {name:getattr(source,name) for name in
                  ('shape','dimension','variables','in_channels','out_channels','input_frames','output_frames','include_initial','ids')}
    attributes['temporal'] = getattr(source,'temporal',True)
    record = {'identity':key,'metadata':source.metadata,'config':config,'attributes':attributes,
              'source_hash':source_hash,'expected_source_md5_matched':bool(expected_md5),
              'x_values_sha256':hx.hexdigest(),'y_values_sha256':hy.hexdigest(),
              'seconds':time.monotonic()-tic,
              'files':{name:{'size':(temporary/name).stat().st_size,'mtime_ns':(temporary/name).stat().st_mtime_ns}
                       for name in ('x.npy','y.npy','coordinates.npy')}}
    for i in sorted(set((0,len(source)//2,len(source)-1))):
        xi,yi = source[i]
        np.testing.assert_array_equal(x[i],xi.numpy())
        np.testing.assert_array_equal(y[i],yi.numpy())
    (temporary/'metadata.json').write_text(json.dumps(record,indent=2)+'\n')
    del x,y
    os.replace(temporary,destination)
    return destination


class CachedDataset(Dataset):
    def __init__(self, directory, identity):
        directory = Path(directory)
        self.record = json.loads((directory/'metadata.json').read_text())
        if self.record['identity'] != identity:
            raise ValueError('Cache identity mismatch')
        for name,info in self.record['files'].items():
            stat = (directory/name).stat()
            if stat.st_size != info['size'] or stat.st_mtime_ns != info['mtime_ns']:
                raise ValueError(f'Cache file changed after verification: {name}')
        for name,value in self.record['attributes'].items():
            setattr(self,name,tuple(value) if name=='shape' else value)
        self.metadata = dict(self.record['metadata'])
        self.metadata['verified_cache_identity'] = identity
        self.metadata['source_hash'] = self.record['source_hash']
        self.metadata['expected_source_md5_matched'] = self.record['expected_source_md5_matched']
        self.coordinates = torch.from_numpy(np.load(directory/'coordinates.npy'))
        self.x = np.load(directory/'x.npy',mmap_mode='r')
        self.y = np.load(directory/'y.npy',mmap_mode='r')
        if self.x.shape != (len(self.ids),*self.shape,self.in_channels) or self.y.shape != (len(self.ids),*self.shape,self.out_channels):
            raise ValueError('Cached arrays have the wrong semantic shape')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,index):
        return torch.from_numpy(np.array(self.x[index],copy=True)),torch.from_numpy(np.array(self.y[index],copy=True))


def load_cache(path, config, root):
    source = open_dataset(path,config)
    identity = cache_identity(source,config)
    directory = Path(root)/identity
    if not (directory/'metadata.json').is_file():
        raise FileNotFoundError('Verified preprocessing cache is absent; run sfo.cache before launching training')
    return CachedDataset(directory,identity)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True)
    a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text())
    for item in plan['datasets']:
        cfg=json.loads(Path(item['config']).read_text())
        dest=prepare_cache(item['data_path'],cfg['data'],plan['cache_root'],item.get('md5'))
        print(json.dumps({'dataset':cfg['name'],'cache':str(dest),'status':'verified'}),flush=True)


if __name__=='__main__':
    main()

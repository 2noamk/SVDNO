"""Inspect real HDF5 metadata before resolving any historical experiment claims."""

import argparse
import hashlib
import json
from pathlib import Path
import h5py


def inspect(path, hash_file=False):
    path=Path(path)
    result={'path':str(path.resolve()),'bytes':path.stat().st_size,'datasets':{},'attributes':{}}
    def serial(value):
        if hasattr(value,'tolist'):
            value=value.tolist()
        if isinstance(value,bytes):
            return value.decode(errors='replace')
        if isinstance(value,list):
            return [serial(v) for v in value]
        return value
    with h5py.File(path,'r') as f:
        result['attributes']={k:serial(v) for k,v in f.attrs.items()}
        groups=[k for k in f if isinstance(f[k],h5py.Group) and 'data' in f[k]]
        result['trajectory_groups']=len(groups)
        root=f[sorted(groups)[0]] if groups else f
        def visit(name,obj):
            if isinstance(obj,h5py.Dataset):
                info={'shape':list(obj.shape),'dtype':str(obj.dtype),'attributes':{k:serial(v) for k,v in obj.attrs.items()}}
                if obj.size and obj.ndim==1 and ('coordinate' in name or name.startswith(('grid/','dimensions/'))):
                    info['first']=serial(obj[0]);info['last']=serial(obj[-1])
                result['datasets'][name]=info
        root.visititems(visit)
    if hash_file:
        md5,sha=hashlib.md5(),hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):
                md5.update(block);sha.update(block)
        result['md5']=md5.hexdigest();result['sha256']=sha.hexdigest()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path');p.add_argument('--hash',action='store_true')
    a=p.parse_args();print(json.dumps(inspect(a.path,a.hash),indent=2))


if __name__=='__main__':
    main()

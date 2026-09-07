"""Acquire one explicitly selected public benchmark and verify its manifest hash."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from .train import atomic_json


def verify(path, source):
    path = Path(path)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            md5.update(block); sha.update(block)
    if source.get('bytes') and path.stat().st_size != source['bytes']:
        raise ValueError('Dataset size mismatch')
    if source.get('md5') and md5.hexdigest() != source['md5']:
        raise ValueError('Dataset MD5 mismatch; do not train on this file')
    result = {'path':str(path.resolve()),'bytes':path.stat().st_size,'md5':md5.hexdigest(),
              'sha256':sha.hexdigest(),'source':source,
              'source_hash_verified':bool(source.get('md5'))}
    atomic_json(str(path) + '.provenance.json', result)
    return result


def acquire(source, root, verify_only=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if source['provider'] == 'The Well':
        if verify_only:
            raise ValueError('Use the pinned Hugging Face revision and preserve its download metadata; verify individual files with inspect_data --hash')
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo_id=source['huggingface_repository'], repo_type='dataset',
                                 revision=source['revision'], local_dir=root/'shear_flow',
                                 allow_patterns=['data/train/*.hdf5','data/valid/*.hdf5','data/test/*.hdf5','*.yaml','README.md'])
        atomic_json(root/'shear_flow'/'source_revision.json', source)
        return {'directory':path,'revision':source['revision']}
    destination = root/source['filename']
    if verify_only or destination.exists():
        return verify(destination, source)
    if not source.get('url'):
        raise ValueError(f"Download the authors' archive from {source['landing_page']}, inspect its members, then pass the real file to inspect_data --hash. Filename is not yet verified.")
    temporary = Path(str(destination) + '.partial')
    offset = temporary.stat().st_size if temporary.exists() else 0
    headers = {'Range':f'bytes={offset}-'} if offset else {}
    with urlopen(Request(source['url'],headers=headers),timeout=120) as response:
        append = offset > 0 and response.status == 206
        if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
            raise ValueError('Server returned an inconsistent resume range')
        with temporary.open('ab' if append else 'wb') as stream:
            while block := response.read(8 * 1024**2):
                stream.write(block)
    result = verify(temporary, source)
    temporary.replace(destination)
    Path(str(temporary)+'.provenance.json').unlink(missing_ok=True)
    result['path'] = str(destination.resolve())
    atomic_json(str(destination)+'.provenance.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset');p.add_argument('--root',required=True)
    p.add_argument('--manifest',default=str(Path(__file__).resolve().parents[1]/'configs/datasets.json'))
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();source=json.loads(Path(a.manifest).read_text())['datasets'][a.dataset]
    print(json.dumps(acquire(source,a.root,a.verify_only),indent=2))


if __name__=='__main__':
    main()

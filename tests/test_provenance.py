import hashlib
import json
import pytest

from sfo.acquire import verify
from sfo.aggregate import aggregate


def test_source_digest_rejects_wrong_bytes(tmp_path):
    file = tmp_path / 'fixture.bin'
    file.write_bytes(b'fixture bytes, not a PDE dataset')
    expected = {'md5': hashlib.md5(file.read_bytes()).hexdigest(), 'bytes': file.stat().st_size}
    assert verify(file, expected)['source_hash_verified']
    file.write_bytes(b'fixture bytes, NOT a PDE dataset')
    with pytest.raises(ValueError, match='MD5 mismatch'):
        verify(file, expected)


def test_aggregate_refuses_mixed_protocols_and_duplicate_seeds(tmp_path):
    files = [tmp_path / f'{seed}.json' for seed in range(10)]
    rows = [dict(seed=i, signature='one-protocol', status='completed', name='fixture', variant='sfo',
                 test={'relative_l2_percent':float(i+1)}) for i in range(10)]
    def save():
        for path, row in zip(files, rows):
            path.write_text(json.dumps(row))
    save()
    assert aggregate(files)['mean'] == 5.5
    rows[-1]['signature'] = 'different-protocol'
    save()
    with pytest.raises(ValueError, match='incomparable runs'):
        aggregate(files)
    rows[-1]['signature'] = 'one-protocol'
    rows[-1]['seed'] = 0
    save()
    with pytest.raises(ValueError, match='Duplicate seeds'):
        aggregate(files)

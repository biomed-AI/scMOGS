"""Input validation and atomic metadata; source data are always read-only."""
import contextlib
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, default=convert, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@contextlib.contextmanager
def lock(path):
    import fcntl
    with open(path, 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def validate_counts(matrix):
    values = matrix.data if sp.issparse(matrix) else np.asarray(matrix)
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.equal(values, np.floor(values)).all()
            or (values > np.iinfo(np.int32).max).any()):
        raise ValueError('Expected finite nonnegative integer raw counts within int32 range')


def read_counts(path, layer=None):
    # Read only the requested count layer, rather than loading all AnnData layers.
    with h5py.File(path, 'r') as f:
        def identifiers(group):
            return pd.Index(group[group.attrs.get('_index', '_index')].asstr()[:])
        cells, features = identifiers(f['obs']), identifiers(f['var'])
        x = f['X'] if layer is None else f['layers'][layer]
        if isinstance(x, h5py.Dataset):
            matrix = sp.csr_matrix(x[:])
        else:
            encoding = x.attrs['encoding-type']
            if isinstance(encoding, bytes): encoding = encoding.decode()
            cls = {'csr_matrix': sp.csr_matrix, 'csc_matrix': sp.csc_matrix}[encoding]
            matrix = cls((x['data'][:], x['indices'][:], x['indptr'][:]), shape=tuple(x.attrs['shape'])).tocsr()
    if not cells.is_unique or not features.is_unique:
        raise ValueError('Cell and feature identifiers must be unique: '+str(path))
    validate_counts(matrix)
    matrix = matrix.astype(np.int32)
    matrix.eliminate_zeros()
    return matrix, cells, features

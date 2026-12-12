"""Run the original blockwise scDesign3 model and assemble verified NB quantiles."""
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread
from scipy.stats import nbinom

from .io import dump, lock, log, validate_counts


def fit_and_assemble(c, only_block=None):
    root = Path(c['output_dir'])
    inp = root/'shared/scdesign3_input'
    prepared = json.loads((inp/'COMPLETE.json').read_text())
    blocks = json.loads((inp/'blocks.json').read_text())
    cache = Path(c['fit_cache']) if c['fit_cache'] else root/'fit_cache'
    cache.mkdir(parents=True, exist_ok=True)
    spec_path = cache/'fit_spec.json'
    with lock(cache/'.cache.lock'):
        if spec_path.exists() and json.loads(spec_path.read_text()) != prepared['fit_spec']:
            raise ValueError('fit_cache was fitted to different inputs/settings; choose another cache')
        dump(spec_path, prepared['fit_spec'])
    if only_block is not None and only_block >= len(blocks):
        raise ValueError('block is outside the prepared block range')
    logs = root/'logs'
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    script = Path(__file__).resolve().parent.parent/'fit_scdesign3.R'
    def fit(block):
        dest = root/'shared/scdesign3_fit'/('block_%03d' % block)
        if all((dest/('rep%02d' % rep)/'COMPLETE.json').exists() for rep in range(c['replicates'])):
            return
        # Locks are per model block, so separate experiments can share completed fits.
        with lock(cache/('block_%03d.lock' % block)):
            with (logs/('scdesign3_block_%03d.log' % block)).open('a') as handle:
                command = [c['rscript'], str(script), str(root), str(block),
                           str(c['cores_per_worker']), str(cache)]
                try:
                    subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError('scDesign3 failed; inspect '+str(handle.name)) from exc
        log('Fitted/generated block %d/%d' % (block+1, len(blocks)))
    if only_block is not None:
        fit(only_block)
        return
    with ThreadPoolExecutor(max_workers=c['workers']) as pool:
        jobs = [pool.submit(fit, i) for i in range(len(blocks))]
        for job in as_completed(jobs): job.result()
    for rep in range(c['replicates']):
        assemble(c, prepared, blocks, rep)


def assemble(c, prepared, blocks, rep):
    root = Path(c['output_dir'])
    dest = root/'shared'/('synthetic_background_rep%02d' % rep)
    if (dest/'COMPLETE.json').exists():
        log('Verified assembled background replicate %d' % rep)
        return
    n, ng = c['n_cells'], prepared['n_genes']
    nf = ng+prepared['n_peaks']
    # Limit peak RAM: write one parameter array at a time (~1.6 GB at 2k cells).
    for key in ['mean', 'dispersion', 'uniform']:
        array = np.empty((n, nf), dtype=np.float64)
        for i, features in enumerate(blocks):
            bd = root/'shared/scdesign3_fit'/('block_%03d/rep%02d' % (i, rep))
            if not (bd/'COMPLETE.json').exists(): raise FileNotFoundError(bd)
            values = np.fromfile(bd/(key+'.bin'), dtype='<f8')
            if len(values) != n*len(features): raise ValueError('Incomplete scDesign3 parameter file: '+str(bd))
            array[:, features] = values.reshape(n, len(features))
        if not np.isfinite(array).all(): raise ValueError('Nonfinite fitted parameters: '+key)
        np.save(dest/(key+'.npy'), array)
        del array
    arrays = {key: np.load(dest/(key+'.npy'), mmap_mode='r') for key in ['mean', 'dispersion', 'uniform']}
    matrices, order = [], []
    for i, features in enumerate(blocks):
        bd = root/'shared/scdesign3_fit'/('block_%03d/rep%02d' % (i, rep))
        x = sp.csr_matrix(mmread(bd/'counts.mtx').T)
        validate_counts(x)
        x = x.astype(np.int32)
        rows = np.linspace(0, n-1, min(32, n), dtype=int)
        cols = np.linspace(0, len(features)-1, min(16, len(features)), dtype=int)
        fi = np.asarray(features)[cols]
        mu, a, u = [np.asarray(arrays[key][np.ix_(rows, fi)]) for key in ['mean', 'dispersion', 'uniform']]
        expected = np.zeros(mu.shape, dtype=np.int32)
        valid = mu > 0
        expected[valid] = nbinom.ppf(u[valid], 1/a[valid], 1/(1+a[valid]*mu[valid])).astype(np.int32)
        np.testing.assert_array_equal(expected, x[rows][:, cols].toarray(), err_msg='R/Python NB quantile mismatch')
        matrices.append(x)
        order.extend(features)
    counts = sp.hstack(matrices, format='csr')[:, np.argsort(order)].tocsr()
    sp.save_npz(dest/'rna.npz', counts[:, :ng])
    sp.save_npz(dest/'atac.npz', counts[:, ng:])
    latent = np.load(dest/'cell_latent.npz')
    info = pd.read_parquet(dest/'cells.parquet')
    dump(dest/'COMPLETE.json', dict(success=True, engine='scDesign3', version='1.4.0',
        n_cells=n, n_genes=ng, n_peaks=prepared['n_peaks'], n_activated=int(latent['q'].sum()),
        activated_by_type=info.assign(q=latent['q']).groupby('source_state').q.sum().astype(int).to_dict(),
        R_Python_NB_quantile_check='Up to 32 cells × 16 features in every block',
        newly_sampled_counts=True, bootstrapped_count_vectors=False))
    log('Assembled scDesign3 background replicate %d' % rep)

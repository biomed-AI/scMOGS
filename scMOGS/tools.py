"""Input validation, RNA initialization and observed-count subgraph sampling."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def read_names(path):
    names = pd.read_csv(path, sep='\t', header=None, dtype=str, keep_default_na=False)
    if names.shape[1] != 1 or names.empty:
        raise ValueError(str(path) + ' must contain one identifier per line, without a header')
    result = pd.Index(names[0])
    if not result.is_unique or (result == '').any():
        raise ValueError(str(path) + ' contains empty or duplicate identifiers')
    return result


def matrix_path(directory, filename):
    """Find an uncompressed or gzip-compressed Matrix Market input."""
    directory = Path(directory)
    for candidate in [directory / filename, directory / (filename + '.gz')]:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Missing matrix: ' + filename + ' (or ' + filename + '.gz)')


def load_inputs(directory):
    directory = Path(directory)
    names = {key: read_names(directory / (key + '_names.tsv')) for key in ['Cell', 'Gene', 'Peak']}
    matrices = []
    for filename in ['Gene_Cell.mtx', 'Peak_Cell.mtx', 'Gene_Peak.mtx']:
        x = sp.csr_matrix(mmread(matrix_path(directory, filename)), dtype=np.float32)
        x.sum_duplicates()
        x.eliminate_zeros()
        x.sort_indices()
        if not np.isfinite(x.data).all() or (x.data < 0).any():
            raise ValueError(filename + ' must contain finite, nonnegative values')
        matrices.append(x)
    rna, atac, prior = matrices
    nc, ng, npk = [len(names[key]) for key in ['Cell', 'Gene', 'Peak']]
    if rna.shape != (ng, nc) or atac.shape != (npk, nc) or prior.shape != (ng, npk):
        raise ValueError('Matrix shapes do not match the ordered gene, peak and cell identifiers')
    if min(nc, ng, npk) < 3:
        raise ValueError('At least three cells, genes and peaks are required')
    for filename, x in [('Gene_Cell.mtx', rna), ('Peak_Cell.mtx', atac)]:
        if (np.asarray(x.sum(0)).ravel() <= 0).any():
            raise ValueError(filename + ' contains cells with zero total counts; perform QC first')
    if not prior.nnz:
        raise ValueError('Gene_Peak.mtx contains no regulatory links')
    return rna, atac, prior, names


def init_cluster(RNA_matrix, custom_n_neighbors=10, n_pcs=40, custom_resolution=0.5,
                 use_rep=None, seed=0):
    """RNA-only Leiden pseudo-labels; no external cell-type annotations are used."""
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(RNA_matrix.T.copy())
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    if use_rep is None:
        n_pcs = min(n_pcs, min(a.shape) - 1)
        sc.pp.pca(a, n_comps=n_pcs, random_state=seed)
        sc.pp.neighbors(a, n_neighbors=min(custom_n_neighbors, a.n_obs-1),
                        n_pcs=n_pcs, random_state=seed)
    else:
        a.obsm['use_rep'] = use_rep
        sc.pp.neighbors(a, use_rep='use_rep', n_neighbors=min(custom_n_neighbors, a.n_obs-1),
                        random_state=seed)
    sc.tl.leiden(a, resolution=custom_resolution, random_state=seed)
    return a.obs['leiden'].astype(int).to_numpy()


def retain_graph_edges(matrix, fraction, seed, modality):
    """Keep ceil(fraction * positive degree) edges per cell (cells x features).

    Rank by observed count; break ties using a seeded per-cell ordering shared
    across retention levels. The observed counts and gene–peak prior are not
    modified by this graph-only filter.
    """
    if not 0 < fraction <= 1:
        raise ValueError('Graph retention must lie in (0, 1]')
    matrix = matrix.tocsr()
    if not np.isfinite(matrix.data).all() or (matrix.data <= 0).any():
        raise ValueError('Expected finite, positive stored counts for graph construction')
    if fraction == 1:
        return matrix.copy()
    keep = np.zeros(matrix.nnz, dtype=bool)
    modality_id = {'RNA': 0, 'ATAC': 1}[modality]
    for cell in range(matrix.shape[0]):
        lo, hi = matrix.indptr[cell:cell+2]
        if hi == lo:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, modality_id, cell]))
        tie = rng.random(hi-lo)
        order = np.lexsort((matrix.indices[lo:hi], tie, -matrix.data[lo:hi].astype(np.float64)))
        n = int(np.ceil(fraction*(hi-lo)))
        keep[lo+order[:n]] = True
    out = matrix.copy()
    out.data[~keep] = 0
    out.eliminate_zeros()
    return out


def weighted_features(matrix, cells, k, rng):
    selected = []
    for cell in cells:
        row = matrix[:, cell].tocoo()
        weights = 1 + row.data.astype(float)
        if len(row.row):
            selected.extend(rng.choice(row.row, min(k, len(row.row)), replace=False,
                                       p=weights / weights.sum()).tolist())
    if not selected:
        raise ValueError('Empty sampled feature set')
    return np.unique(selected)


def batches(rna, atac, cell_size, k, seed):
    """Alternating cell–gene–cell and cell–peak–cell random walks."""
    if cell_size < 1 or k < 1:
        raise ValueError('cell_size and neighbor must be positive')
    rng = np.random.default_rng(seed)
    rc, ac = rna.tocsc(), atac.tocsc()
    rr, ar = rc.tocsr(), ac.tocsr()
    unseen, result = set(range(rna.shape[1])), []

    def hop(matrix, row_matrix, current):
        col = matrix[:, current].tocoo()
        if not len(col.row):
            return None
        w = col.data.astype(float) + 1
        feat = int(rng.choice(col.row, p=w / w.sum()))
        row = row_matrix[feat, :].tocoo()
        available = np.array([i for i in row.col if i in unseen], dtype=int)
        return int(rng.choice(available)) if len(available) else None

    while unseen:
        seedcell = int(rng.choice(sorted(unseen)))
        cells = [seedcell]
        unseen.remove(seedcell)
        current, attempts = seedcell, 0
        while unseen and len(cells) < cell_size:
            nxt = hop(rc, rr, current) if attempts % 2 == 0 else hop(ac, ar, current)
            attempts += 1
            if nxt is None:
                if attempts % 10:
                    continue
                nxt = int(rng.choice(sorted(unseen)))
            cells.append(nxt)
            unseen.remove(nxt)
            current = nxt
        cells = np.asarray(cells, dtype=int)
        result.append(dict(cell_index=cells,
                           gene_index=weighted_features(rc, cells, k, rng),
                           peak_index=weighted_features(ac, cells, k, rng)))
    return result


def subgraph_extract(RNA_matrix, ATAC_matrix, neighbor=(20,), cell_size=50, seed=20261030):
    """Return sampled batches, traversal order and feature sampling counts."""
    k = int(neighbor[0]) if isinstance(neighbor, (list, tuple)) else int(neighbor)
    indices = batches(RNA_matrix, ATAC_matrix, cell_size, k, seed)
    node_ids = np.concatenate([b['cell_index'] for b in indices])
    counts = [np.zeros(n, dtype=np.int64) for n in
              [RNA_matrix.shape[1], RNA_matrix.shape[0], ATAC_matrix.shape[0]]]
    for batch in indices:
        for key, count in zip(['cell_index', 'gene_index', 'peak_index'], counts):
            count[batch[key]] += 1
    if not (counts[0] == 1).all():
        raise ValueError('Each cell must occur exactly once in the sampled subgraphs')
    return indices, node_ids, counts

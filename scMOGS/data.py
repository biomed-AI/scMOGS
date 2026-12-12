"""Prepare compact node features and reconstruction targets from observed counts."""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from .bridge import make_bridge
from .preprocessing import normalized_counts, log1p_sparse, standardize, compact_latent
from .tools import retain_graph_edges


FEATURE_CONFIG = dict(feature_z_clip=5.0, context_rna_features=3000,
                      context_components_per_modality=30, context_seeds=[1101, 1102])
EDGE_SEED = 20261117


def standardize_blocks(matrix, path, clip=5.0):
    """Column-wise standardization, with disk-backed targets for large datasets."""
    matrix = matrix.tocsc()
    path = Path(path)
    target = np.lib.format.open_memmap(str(path), mode='w+', dtype=np.float32, shape=matrix.shape)
    for lo in range(0, matrix.shape[1], 1024):
        hi = min(lo + 1024, matrix.shape[1])
        target[:, lo:hi] = standardize(matrix[:, lo:hi].toarray(), clip)[0]
    target.flush()
    del target
    return np.load(path, mmap_mode='r')


def prepare_data(rna, atac, prior, indices, labels, sampling_counts, directory, *, edge_retention=0.75):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rx, ax = rna.T.tocsr(), atac.T.tocsr()
    # Filter full per-cell graphs before restricting them to sampled node sets.
    rx_graph = retain_graph_edges(rx, edge_retention, EDGE_SEED, 'RNA')
    ax_graph = retain_graph_edges(ax, edge_retention, EDGE_SEED, 'ATAC')
    graph_stats = dict(retention=edge_retention, seed=EDGE_SEED,
                       rna_original_nnz=int(rx.nnz), rna_retained_nnz=int(rx_graph.nnz),
                       atac_original_nnz=int(ax.nnz), atac_retained_nnz=int(ax_graph.nnz),
                       rna_fraction=float(rx_graph.nnz/max(rx.nnz, 1)),
                       atac_fraction=float(ax_graph.nnz/max(ax.nnz, 1)))
    c = FEATURE_CONFIG
    print('Preparing normalized molecular targets and compact node features...', flush=True)
    rlog = log1p_sparse(normalized_counts(rx))
    rz = standardize_blocks(rlog, directory/'RNA_standardized.npy', c['feature_z_clip'])
    plog = log1p_sparse(normalized_counts(ax))
    pz = standardize_blocks(plog, directory/'ATAC_standardized.npy', c['feature_z_clip'])
    del plog
    pn = (sp.diags(1/np.maximum(np.asarray(prior.sum(1)).ravel(), 1e-12)) @ prior).tocsr()
    alog = log1p_sparse((normalized_counts(ax) @ pn.T).tocsr())
    az = standardize_blocks(alog, directory/'gene_activity_standardized.npy', c['feature_z_clip'])
    del alog
    latent, selected = compact_latent(rlog, ax, c)
    nc = rx.shape[0]
    rg, ag = rz.T @ latent / nc, az.T @ latent / nc
    pnorm = sp.diags(1/np.maximum(np.asarray(prior.sum(0)).ravel(), 1e-12)) @ prior.T
    features = [standardize(latent, c['feature_z_clip'])[0],
                standardize(np.column_stack([rg, ag]), c['feature_z_clip'])[0],
                standardize(np.column_stack([pz.T @ latent / nc, pnorm @ rg]), c['feature_z_clip'])[0]]
    for name, x in zip(['cell', 'gene', 'peak'], features):
        np.save(directory/(name+'_features.npy'), x)
    np.save(directory/'context_gene_indices.npy', selected)
    return dict(rx=rx, ax=ax, rx_graph=rx_graph, ax_graph=ax_graph, graph_stats=graph_stats,
                prior=prior, rz=rz, pz=pz, features=features,
                batches=indices, labels=np.asarray(labels), sampling_counts=sampling_counts)


def tensors(data, batch, device):
    ci, gi, pi = [batch[key] for key in ['cell_index', 'gene_index', 'peak_index']]
    nc, ng, npk = len(ci), len(gi), len(pi)
    r, a = data['rx_graph'][ci][:, gi].tocoo(), data['ax_graph'][ci][:, pi].tocoo()
    arrays = [np.stack([r.col+nc, r.row]), np.stack([r.row, r.col+nc]),
              np.stack([a.col+nc+ng, a.row]), np.stack([a.row, a.col+nc+ng])]
    features = [torch.as_tensor(x[ix], dtype=torch.float32, device=device)
                for x, ix in zip(data['features'], [ci, gi, pi])]
    types = torch.as_tensor(np.repeat(np.arange(3), [nc, ng, npk]), dtype=torch.long, device=device)
    edges = torch.as_tensor(np.concatenate(arrays, axis=1), dtype=torch.long, device=device)
    relations = torch.as_tensor(np.repeat(np.arange(4), [x.shape[1] for x in arrays]),
                                dtype=torch.long, device=device)
    bridge = make_bridge(data['prior'], gi, pi, nc, device=device)
    return features, types, edges, relations, bridge

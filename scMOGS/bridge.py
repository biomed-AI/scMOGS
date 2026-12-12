"""Sparse gene–peak contexts for cross-modal representation learning."""
from dataclasses import dataclass
import hashlib

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


def validate_orders(genes, peaks, prior_genes, prior_peaks):
    for actual, expected, label in [(genes, prior_genes, 'gene'), (peaks, prior_peaks, 'peak')]:
        actual, expected = np.asarray(actual, dtype=str), np.asarray(expected, dtype=str)
        if actual.ndim != 1 or len(np.unique(actual)) != len(actual):
            raise ValueError('Nonunique or invalid ' + label + ' IDs')
        if not np.array_equal(actual, expected):
            raise ValueError('Prior ' + label + ' order mismatch')


@dataclass(frozen=True)
class BatchBridge:
    p_to_g: torch.Tensor
    g_to_p: torch.Tensor
    gene_positions: torch.Tensor
    peak_positions: torch.Tensor
    gene_linked: torch.Tensor
    peak_linked: torch.Tensor
    fingerprint: str
    nnz: int

    def validate(self, node_type, dtype):
        for typ, pos in [(1, self.gene_positions), (2, self.peak_positions)]:
            if not torch.equal(torch.nonzero(node_type == typ, as_tuple=False).flatten(), pos):
                raise ValueError('Bridge node positions differ from graph node order')
        for x in [self.p_to_g, self.g_to_p]:
            if x.device != node_type.device or x.dtype != dtype or not x.is_coalesced():
                raise ValueError('Bridge device, dtype or COO coalescing mismatch')


def make_bridge(prior, genes, peaks, n_cells, device='cpu', dtype=torch.float32):
    gi, pi = [np.asarray(x, dtype=np.int64) for x in (genes, peaks)]
    if n_cells < 0:
        raise ValueError('Negative cell count')
    for ix, size in [(gi, prior.shape[0]), (pi, prior.shape[1])]:
        if ix.ndim != 1 or len(np.unique(ix)) != len(ix):
            raise ValueError('Invalid or repeated batch indices')
        if len(ix) and (ix.min() < 0 or ix.max() >= size):
            raise ValueError('Batch index outside prior')
    if not np.isfinite(prior.data).all() or (prior.data < 0).any():
        raise ValueError('Prior must be finite and nonnegative')
    r = prior.tocsr()[gi][:, pi].astype(np.float64)
    r.sum_duplicates(); r.eliminate_zeros(); r.sort_indices()
    dg, dp = np.asarray(r.sum(1)).ravel(), np.asarray(r.sum(0)).ravel()
    invg = np.divide(1., dg, out=np.zeros_like(dg), where=dg > 0)
    invp = np.divide(1., dp, out=np.zeros_like(dp), where=dp > 0)
    def coo(x):
        x = x.tocoo()
        indices = torch.as_tensor(np.stack([x.row, x.col]), dtype=torch.long, device=device)
        values = torch.as_tensor(x.data, dtype=dtype, device=device)
        return torch.sparse_coo_tensor(indices, values, x.shape, device=device).coalesce()
    digest = hashlib.sha256(b'scMOGS-directional-context')
    digest.update(np.asarray([n_cells], dtype=np.int64).tobytes())
    for x in [gi, pi, r.indptr, r.indices, r.data]:
        digest.update(x.tobytes())
    gp = torch.arange(n_cells, n_cells + len(gi), device=device)
    pp = torch.arange(n_cells + len(gi), n_cells + len(gi) + len(pi), device=device)
    return BatchBridge(coo(sp.diags(invg) @ r), coo(sp.diags(invp) @ r.T),
                       gp, pp, torch.as_tensor(dg > 0, device=device),
                       torch.as_tensor(dp > 0, device=device), digest.hexdigest(), int(r.nnz))


class BridgeUpdate(nn.Module):
    def __init__(self, dim, heads, bottleneck=32, seed=20261103):
        super().__init__()
        # Context initialization has its own reproducible CPU RNG stream.
        with torch.random.fork_rng(devices=[]):
            # torch.manual_seed would also reset CUDA dropout streams, which
            # fork_rng(devices=[]) does not restore. Seed only the CPU stream.
            generator = torch.Generator(device='cpu').manual_seed(seed)
            torch.set_rng_state(generator.get_state())
            self.p_to_g = nn.Sequential(nn.Linear(dim, bottleneck, bias=False), nn.GELU(),
                                        nn.Linear(bottleneck, dim, bias=False))
            self.g_to_p = nn.Sequential(nn.Linear(dim, bottleneck, bias=False), nn.GELU(),
                                        nn.Linear(bottleneck, dim, bias=False))
            self.beta = nn.Parameter(torch.zeros(2))
            self.norm = nn.LayerNorm(dim, elementwise_affine=False)
            self.synergy = nn.ModuleList([
                nn.Sequential(nn.Linear(dim, bottleneck, bias=False), nn.GELU(),
                              nn.Linear(bottleneck, heads, bias=False)) for _ in range(2)])
            self.gamma = nn.Parameter(torch.full((2, heads), .1))

    def forward(self, states, node_type, bridge):
        bridge.validate(node_type, states.dtype)
        gene, peak = states[bridge.gene_positions], states[bridge.peak_positions]
        cg = torch.sparse.mm(bridge.p_to_g, peak)
        cp = torch.sparse.mm(bridge.g_to_p, gene)
        dg = torch.tanh(self.beta[0]) * self.p_to_g(self.norm(cg)) * bridge.gene_linked[:, None]
        dp = torch.tanh(self.beta[1]) * self.g_to_p(self.norm(cp)) * bridge.peak_linked[:, None]
        delta = torch.zeros_like(states)
        delta = delta.index_copy(0, bridge.gene_positions, dg)
        delta = delta.index_copy(0, bridge.peak_positions, dp)
        return states + delta, delta

    def logits(self, relation, cell, source_delta):
        return self.gamma[relation] * self.synergy[relation](cell * source_delta)

"""Prepare paired real fitting counts, feature blocks and synthetic cell design."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmwrite

from .io import digest, dump, log, read_counts, signature


PBMC_TYPES = ['CD8_Tem_Temra', 'CD8_Tem_Trm', 'CD8_Tcm_Naive', 'CD4_Tcm_Naive',
              'CD4_Treg', 'CD4_Th17', 'B_Memory', 'B_Naive', 'NK_CD16pos', 'NK_CD16neg']


def activation_design(c, types, rep):
    """Draw the requested distinct types independently of other RNG streams."""
    fractions = c.get('positive_fractions')
    selection_seed = None
    if fractions is None:
        n_selected = c.get('n_activated_types', 3)
        if not isinstance(n_selected, int) or isinstance(n_selected, bool) or n_selected < 1:
            raise ValueError('n_activated_types must be a positive integer')
        if n_selected > len(types):
            raise ValueError('n_activated_types (%d) exceeds the number of fitted cell_types (%d)' %
                             (n_selected, len(types)))
        values = c.get('activation_fractions', [0.7, 0.8, 0.9])
        if len(values) != n_selected:
            raise ValueError('Provide exactly n_activated_types values for activation_fractions')
        if not all(np.isfinite(f) and 0 < f <= 1 for f in values):
            raise ValueError('activation_fractions must contain finite fractions in (0,1]')
        selection_seed = int(c['seed']+rep*10000+3001)
        selected = np.random.default_rng(selection_seed).choice(len(types), size=n_selected, replace=False)
        fractions = {types[int(i)]: float(f) for i, f in zip(selected, values)}
        mode = 'random_types'
    else:
        if not fractions or not set(fractions) <= set(types):
            raise ValueError('positive_fractions keys must be among the fitted cell_types')
        if not all(np.isfinite(f) and 0 <= f <= 1 for f in fractions.values()):
            raise ValueError('positive_fractions values must be finite and lie in [0,1]')
        fractions = dict(fractions)
        mode = 'specified_types'
    return dict(selection_mode=mode, replicate=rep, seed=c['seed'],
                selection_seed=selection_seed, n_activated_types=len(fractions), selected_types=list(fractions),
                positive_fractions=fractions, shared_across_scan_settings=True)


def cell_design(c, types, rep):
    n, nt, nd = c['n_cells'], len(types), c['n_pseudo_donors']
    if n % nt or nd > n:
        raise ValueError('n_cells must be divisible by the number of types and >= n_pseudo_donors')
    rng = np.random.default_rng(c['seed']+rep*10000+2001)
    codes = np.arange(n) % nt
    rng.shuffle(codes)
    donors = np.zeros(n, dtype=int)
    for t in range(nt):
        ix = np.flatnonzero(codes == t)
        rng.shuffle(ix)
        donors[ix] = (np.arange(len(ix))+int(rng.integers(nd))) % nd
    q = np.zeros(n, dtype=float)
    design = activation_design(c, types, rep)
    for name, fraction in design['positive_fractions'].items():
        ix = np.flatnonzero(codes == types.index(name))
        wanted = int(round(len(ix)*fraction))
        if design['selection_mode'] == 'random_types' and wanted == 0:
            raise ValueError('Too few cells for an activated type; increase n_cells or activation_fractions')
        queues = [rng.permutation(ix[donors[ix] == d]).tolist() for d in range(nd)]
        chosen = []
        while len(chosen) < wanted:
            for queue in queues:
                if queue and len(chosen) < wanted:
                    chosen.append(queue.pop())
        q[chosen] = 1
    if not 0 < q.sum() < n:
        raise ValueError('The design must contain both activated and inactive cells')
    arng = np.random.default_rng(c['seed']+rep*10000+4201)
    amplitude = np.clip(arng.lognormal(-0.5*c['activity_log_sd']**2, c['activity_log_sd'], n),
                        c['activity_min'], c['activity_max'])
    cells = ['SYN_R%02d_C%05d' % (rep, i) for i in range(n)]
    info = pd.DataFrame(dict(cell_id=cells, source_state=np.asarray(types)[codes],
                             pseudo_donor=['D%02d' % d for d in donors]))
    return dict(types=codes, donor=donors, q=q, activity=q*amplitude), info


def prepare(c):
    root = Path(c['output_dir'])
    shared = root/'shared'
    inp = shared/'scdesign3_input'
    inp.mkdir(parents=True, exist_ok=True)
    paths = [Path(c['rna_h5ad']), Path(c['atac_h5ad'])]
    fingerprints = {str(p): digest(p) for p in paths}
    done = inp/'COMPLETE.json'
    if done.exists():
        saved = json.loads(done.read_text())
        if saved['input_sha256'] != fingerprints:
            raise ValueError('Fitting inputs have changed; use a new output_dir')
        log('Verified existing scDesign3 preparation')
        return
    rna, cells, genes = read_counts(paths[0], c['counts_layer'])
    atac, acells, peaks = read_counts(paths[1], c['counts_layer'])
    if max([c['n_program_genes']]+(c['program_gene_scan'] or [])) > len(genes):
        raise ValueError('A requested program size exceeds the number of measured genes')
    if len(cells) != len(acells) or set(cells) != set(acells):
        raise ValueError('RNA and ATAC must contain exactly the same uniquely named cells')
    atac = atac[acells.get_indexer(cells)]
    ann = ad.read_h5ad(paths[0], backed='r')
    obs = ann.obs.reindex(cells).copy()
    ann.file.close()
    key = c['cell_type_key']
    if key not in obs or obs[key].isna().any():
        raise ValueError('Missing cell-type fitting labels in RNA .obs['+repr(key)+']')
    labels = obs[key].astype(str).to_numpy()
    available = set(labels)
    types = c['cell_types'] or (PBMC_TYPES if available == set(PBMC_TYPES) else sorted(available))
    if len(types) < 2 or len(set(types)) != len(types) or not set(types) <= available:
        raise ValueError('Specify at least two distinct, available cell_types')
    activation_design(c, types, 0)
    if c['n_cells'] % len(types) or c['n_pseudo_donors'] > c['n_cells']:
        raise ValueError('n_cells must be divisible by the number of fitted types and >= n_pseudo_donors')
    # All counts are genuine paired observations, not pre-normalized values.
    rng = np.random.default_rng(c['fit_seed']+7001)
    selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == t),
        min(int((labels == t).sum()), c['n_fit_per_type_max']), replace=False) for t in types]))
    rna, atac = rna[selected].tocsr(), atac[selected].tocsr()
    meta = pd.DataFrame(dict(cell_id=cells[selected], cell_type=labels[selected]))
    for optional in ['major_type', 'original_label', 'source_index']:
        if optional in obs:
            meta[optional] = obs.iloc[selected][optional].to_numpy()
    scaling = {}
    for mod, x in [('rna', rna), ('atac', atac)]:
        depth = np.log1p(np.asarray(x.sum(1)).ravel())
        mean, sd = float(depth.mean()), float(depth.std())
        scaling[mod] = dict(mean=mean, sd=sd)
        meta['log_'+mod+'_depth'] = (depth-mean)/max(sd, 1e-12)
        sp.save_npz(inp/(mod+'.npz'), x)
    for name, identifiers in [('Gene', genes), ('Peak', peaks)]:
        (shared/(name+'_names.tsv')).write_text('\n'.join(identifiers)+'\n')
    meta.to_csv(inp/'cells.tsv', sep='\t', index=False)
    from .genomics import prepare_genomics
    if c['reference_dir']:
        prepare_genomics(c)
    block_path = c['blocks_file']
    if not block_path and paths[0].parent == paths[1].parent:
        candidate = paths[0].parent/'blocks.json'
        if candidate.exists(): block_path = candidate
    nf, ng = len(genes)+len(peaks), len(genes)
    if block_path:
        blocks = json.loads(Path(block_path).read_text())
    else:
        prior_path = shared/'simulation_prior.npz'
        if prior_path.exists():
            prior = sp.load_npz(prior_path).tocsc()
            parents = np.full(len(peaks), -1, dtype=int)
            for peak in np.flatnonzero(np.diff(prior.indptr)):
                lo, hi = prior.indptr[peak:peak+2]
                parents[peak] = prior.indices[lo+np.argmax(prior.data[lo:hi])]
            order = []
            grouped = {}
            for peak in np.flatnonzero(parents >= 0):
                grouped.setdefault(int(parents[peak]), []).append(ng+int(peak))
            for gene in range(ng):
                order.append(gene)
                order.extend(grouped.get(gene, []))
            order.extend((ng+np.flatnonzero(parents < 0)).tolist())
        else:
            raise ValueError('Provide --blocks_file or --reference_dir to construct joint RNA/ATAC feature blocks')
        blocks = [order[i:i+c['block_size']] for i in range(0, nf, c['block_size'])]
    flat = [i for block in blocks for i in block]
    if sorted(flat) != list(range(nf)) or any(not b or len(b) > c['block_size'] for b in blocks):
        raise ValueError('blocks must cover every RNA/ATAC feature exactly once, with size <= block_size')
    joined = sp.hstack([rna, atac], format='csr')
    for i, features in enumerate(blocks):
        bd = inp/('block_%03d' % i)
        bd.mkdir(exist_ok=True)
        np.savetxt(bd/'feature_indices.tsv', features, fmt='%d')
        mmwrite(str(bd/'counts.mtx'), joined[:, features].T, field='integer', symmetry='general')
    dump(inp/'blocks.json', blocks)
    type_labels = meta.cell_type.to_numpy()
    for rep in range(c['replicates']):
        latent, info = cell_design(c, types, rep)
        rng = np.random.default_rng(c['seed']+rep*10000+2001)
        sources = np.asarray([rng.choice(np.flatnonzero(type_labels == types[t])) for t in latent['types']])
        cov = meta.iloc[sources][['cell_type', 'log_rna_depth', 'log_atac_depth']].reset_index(drop=True)
        cov.insert(0, 'cell_id', info.cell_id.to_numpy())
        cov.to_csv(inp/('new_covariates_rep%02d.tsv' % rep), sep='\t', index=False)
        dest = shared/('synthetic_background_rep%02d' % rep)
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/'cell_latent.npz', **latent)
        activation = activation_design(c, types, rep)
        activation['n_activated'] = int(latent['q'].sum())
        activation['activated_by_type'] = info.assign(q=latent['q']).groupby('source_state').q.sum().astype(int).to_dict()
        dump(dest/'activation_design.json', activation)
        info['major_type'] = meta.groupby('cell_type').major_type.first().reindex(info.source_state).to_numpy() if 'major_type' in meta else info.source_state
        info.to_parquet(dest/'cells.parquet', index=False)
        pd.DataFrame(dict(cell_id=info.cell_id, reference_covariate_cell=meta.cell_id.iloc[sources].to_numpy())).to_parquet(dest/'covariate_sources.parquet', index=False)
    fit_spec = dict(input_sha256=fingerprints, counts_layer=c['counts_layer'], selected_cells_sha256=signature(meta.cell_id.tolist()),
                    cell_type_sha256=signature(meta.cell_type.tolist()), n_genes=len(genes), n_peaks=len(peaks),
                    blocks_sha256=signature(blocks), fit_seed=c['fit_seed'], mu_formula='cell_type',
                    sigma_formula='1', copula='gaussian', DT=True,
                    R_script_sha256=digest(Path(__file__).resolve().parent.parent/'fit_scdesign3.R'))
    dump(shared/'execution_spec.json', dict(seed=c['seed'], fit_seed=c['fit_seed']))
    dump(done, dict(success=True, input_sha256=fingerprints, n_fit_cells=len(meta), n_cells=c['n_cells'],
                    n_genes=len(genes), n_peaks=len(peaks), n_blocks=len(blocks), cell_types=types,
                    fit_type_counts=meta.cell_type.value_counts().to_dict(), depth_scaling=scaling,
                    depth_covariates_used_in_mu_formula=False, fit_spec=fit_spec,
                    dependence='Type-specific joint Gaussian copula within feature blocks; independent residuals across blocks'))
    log('Prepared %d real cells, %d types, %d joint feature blocks' % (len(meta), len(types), len(blocks)))

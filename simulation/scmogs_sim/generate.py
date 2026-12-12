"""ActX2 mechanism: activated programs, signed QTLs and matched-LD GWAS."""
import gzip
import json
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmwrite
from scipy.stats import nbinom, norm

from .genetics import coefficients, calibrate, expectation
from .io import digest, dump, log, validate_counts
from .local_ld import local_gwas_z, prepare_local_ld


def choose_architecture(pool, n, separation, rng):
    selected, genes, peaks, bins, positions = [], set(), set(), set(), {}
    for i in rng.permutation(len(pool)):
        r = pool.iloc[i]
        if (r.gene_id in genes or r.peak_index in peaks or r.ld_block in bins
                or any(abs(r.bp-p) < separation for p in positions.get(r.chr, []))):
            continue
        selected.append(i)
        genes.add(r.gene_id)
        peaks.add(r.peak_index)
        bins.add(r.ld_block)
        positions.setdefault(r.chr, []).append(r.bp)
        if len(selected) == n: break
    if len(selected) != n:
        raise ValueError('Only %d eligible separated loci found; requested %d. Check feature overlap, detection and chromosomes.' % (len(selected), n))
    return pool.iloc[selected].sort_values(['chr', 'bp']).reset_index(drop=True)


def conditions(c):
    settings = [(c['n_program_genes'], c['log_fold'])]
    settings += [(n, c['log_fold']) for n in c['program_gene_scan'] or []]
    settings += [(c['n_program_genes'], lf) for lf in c['log_fold_scan'] or []]
    return list(dict.fromkeys(settings))


def quantile_counts(c, rep, modality, base, features, delta):
    """Original fixed-U NB mean intervention; zero shifts retain exact counts."""
    features = np.asarray(features, dtype=int)
    if len(features) != len(np.unique(features)) or delta.shape != (base.shape[0], len(features)):
        raise ValueError('Invalid intervention feature indices/dimensions')
    if not np.isfinite(delta).all() or (np.abs(delta) > 8).any():
        raise ValueError('Combined natural-log mean shift exceeds the original bound of 8')
    shared = Path(c['output_dir'])/'shared'
    ng = len((shared/'Gene_names.tsv').read_text().splitlines())
    bg = shared/('synthetic_background_rep%02d' % rep)
    rows, cols = np.nonzero(delta)
    index = features[cols]+(0 if modality == 'rna' else ng)
    mu, alpha, u = [np.asarray(np.load(bg/(key+'.npy'), mmap_mode='r')[rows, index])
                    for key in ['mean', 'dispersion', 'uniform']]
    new_mu = mu*np.exp(delta[rows, cols])
    values = np.zeros(len(rows), dtype=float)
    good = new_mu > 0
    values[good] = nbinom.ppf(u[good], 1/alpha[good], 1/(1+alpha[good]*new_mu[good]))
    validate_counts(values)
    original = base[:, features].toarray()
    changed = original.copy()
    changed[rows, cols] = values.astype(np.int32)
    selector = sp.csr_matrix((np.ones(len(features)), (np.arange(len(features)), features)),
                             shape=(len(features), base.shape[1]))
    out = (base+(sp.csr_matrix(changed)-base[:, features])@selector).tocsr().astype(np.int32)
    out.eliminate_zeros()
    validate_counts(out)
    return out


def make_design(c, rep, base_rna, base_atac, latent, info):
    shared = Path(c['output_dir'])/'shared'
    dest = shared/'design'/('rep%02d' % rep)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'COMPLETE.json').exists():
        return dest
    pool = pd.read_parquet(shared/'causal_candidate_pool.parquet')
    rd = np.asarray((base_rna > 0).mean(0)).ravel()
    ap = np.asarray((base_atac > 0).mean(0)).ravel()
    pool['rna_detection'], pool['atac_detection'] = rd[pool.gene_index], ap[pool.peak_index]
    pool = pool[(pool.rna_detection >= c['min_detection']) & (pool.atac_detection >= c['min_detection'])].reset_index(drop=True)
    seed = c['seed']+rep*10000
    rng = np.random.default_rng(seed)
    arch = choose_architecture(pool, c['n_causal_genes'], c['min_separation_bp'], rng)
    nref = len(pd.read_csv(shared/'reference_fam.tsv', sep='\t', header=None))
    if c['n_pseudo_donors'] > nref:
        raise ValueError('n_pseudo_donors exceeds the number of reference individuals')
    donor_ref = {int(b): rng.choice(nref, c['n_pseudo_donors'], replace=False) for b in arch.ld_block.unique()}
    x = np.zeros((nref, len(arch)), dtype=np.float64)
    for ch in c['chromosomes']:
        ix = np.flatnonzero(arch.chr.to_numpy() == ch)
        if not len(ix): continue
        xx = np.load(shared/('reference_X_chr%d.npy' % ch), mmap_mode='r')
        x[:, ix] = xx[:, arch.iloc[ix].cache_column.to_numpy()]
    p = coefficients('joint', len(arch), np.random.default_rng(seed+17),
                     c['molecular_log_effect'], c['molecular_log_effect'])
    beta, variance, scale = calibrate(p, float(latent['q'].mean()), x, arch.ld_block.to_numpy(), c['h2'])
    if not np.isclose(variance, c['h2'], rtol=0, atol=1e-8):
        raise AssertionError('Target heritability not achieved')
    donor_x = np.zeros((c['n_pseudo_donors'], len(arch)), dtype=np.float64)
    for block, refs in donor_ref.items():
        ix = np.flatnonzero(arch.ld_block.to_numpy() == block)
        donor_x[:, ix] = x[refs][:, ix]
    dr, da = expectation(p, donor_x[latent['donor']], latent['q'])
    for name, values in p.items(): arch[name] = values
    arch['beta_trait'] = beta
    arch.to_parquet(dest/'architecture.parquet', index=False)
    np.savez_compressed(dest/'genetic_delta.npz', delta_rna=dr, delta_atac=da)
    pd.DataFrame(donor_x, columns=arch.snp_id, index=['D%02d' % d for d in range(len(donor_x))]).rename_axis('pseudo_donor').reset_index().to_parquet(dest/'donor_genotype_truth.parquet', index=False)
    # Nested programs start with causal genes, allowing PG < causal SNP count.
    prng = np.random.default_rng(seed+4101)
    first = arch.gene_index.to_numpy()
    # Extra program genes use the source study's detectable mapped candidates.
    eligible = np.sort(pool.gene_index.unique())
    largest = max(n for n, lf in conditions(c))
    if largest > len(eligible):
        raise ValueError('Requested PG exceeds detection-qualified mapped program genes')
    remaining = np.setdiff1d(eligible, first)
    order = np.r_[first, prng.permutation(remaining)]
    np.save(dest/'program_gene_order.npy', order)
    np.save(dest/'gene_loadings.npy', prng.uniform(c['loading_min'], c['loading_max'], base_rna.shape[1]))
    grng = np.random.default_rng(seed+500)
    chi, null_noise, nout = [], [], 0
    with gzip.open(dest/'simulated_gwas.tsv.gz', 'wt', compresslevel=3) as handle:
        for j, ch in enumerate(c['chromosomes']):
            meta = pd.read_parquet(shared/('reference_variants_chr%d.parquet' % ch))
            keep = meta.is_output.to_numpy() | meta.SNP.isin(arch.snp_id).to_numpy()
            meta = meta.loc[keep].copy()
            xx = np.load(shared/('reference_X_chr%d.npy' % ch), mmap_mode='r')[:, meta.cache_column.to_numpy()]
            causal = arch.chr.to_numpy() == ch
            blocks = ch*1000000+(meta.BP.to_numpy()-1)//1000000
            z, mean, noise = local_gwas_z(xx, blocks, x[:, causal], arch.loc[causal, 'ld_block'].to_numpy(), beta[causal], c['n_gwas'], grng)
            unlinked = ~np.isin(blocks, arch.ld_block)
            if mean[unlinked].any(): raise AssertionError('Signal outside causal LD bins')
            out = meta[['SNP', 'CHR', 'BP', 'A1', 'A2', 'MAF']].copy()
            out['N'], out['Z'] = c['n_gwas'], z
            out['P'] = np.maximum(2*norm.sf(abs(z)), np.nextafter(0., 1.))
            out['BETA'], out['SE'] = z/np.sqrt(c['n_gwas']), 1/np.sqrt(c['n_gwas'])
            out[['SNP', 'CHR', 'BP', 'A1', 'A2', 'N', 'Z', 'P', 'BETA', 'SE', 'MAF']].to_csv(handle, sep='\t', index=False, header=j == 0, float_format='%.9g')
            chi.append(z*z)
            null_noise.append(noise[unlinked]**2)
            nout += len(out)
    dump(dest/'COMPLETE.json', dict(success=True, replicate=rep, seed=seed, n_causal_snps=len(arch),
        h2_target=c['h2'], h2_realized=variance, trait_coefficient_rescaling=scale,
        qbar=float(latent['q'].mean()), n_gwas=c['n_gwas'], n_output_snps=nout,
        mean_chisq=float(np.concatenate(chi).mean()),
        mean_chisq_in_noncausal_bins=float(np.concatenate(null_noise).mean()) if sum(map(len, null_noise)) else None,
        pseudo_donor_reference_indices_by_independent_bin=donor_ref,
        GWAS_genome_build='GRCh37', matched_LD='Empirical within-bin LD; independent 1Mb bins',
        program_and_LF_scans_share_architecture_and_GWAS=True))
    return dest


def generate_case(c, rep, ngenes, log_fold, destination, design):
    shared = Path(c['output_dir'])/'shared'
    run = destination/'outputs'/('joint_rep%02d' % rep)
    if (run/'SIMULATED.json').exists():
        manifest = json.loads((run/'run_manifest.json').read_text())
        for name, expected in manifest['output_sha256'].items():
            if digest(run/name) != expected: raise ValueError('A completed output was modified: '+str(run/name))
        return
    for name in ['multiome', 'model_input', 'truth', 'gwas', 'reports']:
        (run/name).mkdir(parents=True, exist_ok=True)
    bg = shared/('synthetic_background_rep%02d' % rep)
    latent, info = dict(np.load(bg/'cell_latent.npz')), pd.read_parquet(bg/'cells.parquet')
    activation_path = bg/'activation_design.json'
    activation = json.loads(activation_path.read_text()) if activation_path.exists() else None
    arch = pd.read_parquet(design/'architecture.parquet')
    delta = np.load(design/'genetic_delta.npz')
    order = np.load(design/'program_gene_order.npy')
    if ngenes > len(order): raise ValueError('n_program_genes exceeds the number of measured genes')
    chosen = np.sort(order[:ngenes])
    loadings, parents = np.load(design/'gene_loadings.npy'), np.load(shared/'peak_parent_gene.npy')
    chosen_peaks = np.flatnonzero(np.isin(parents, chosen))
    feature_table, changes = [], {}
    for mod, names_file, features, loads, key in [
        ('rna', 'Gene_names.tsv', chosen, loadings[chosen], 'gene_index'),
        ('atac', 'Peak_names.tsv', chosen_peaks, loadings[parents[chosen_peaks]], 'peak_index')]:
        base = sp.load_npz(bg/(mod+'.npz'))
        state = latent['activity'][:, None]*log_fold*c[mod+'_multiplier']*loads[None, :]
        sham = quantile_counts(c, rep, mod, base, features, state)
        all_features = np.union1d(features, arch[key])
        combined = np.zeros((base.shape[0], len(all_features)), dtype=float)
        combined[:, np.searchsorted(all_features, features)] += state
        combined[:, np.searchsorted(all_features, arch[key])] += delta['delta_'+mod]
        observed = quantile_counts(c, rep, mod, base, all_features, combined)
        inactive = latent['q'] == 0
        if (observed[inactive] != base[inactive]).nnz:
            raise AssertionError('Inactive cells were perturbed')
        names = pd.Index((shared/names_file).read_text().splitlines())
        ann = ad.AnnData(observed, obs=pd.DataFrame(index=pd.Index(info.cell_id, name='cell_id')),
                         var=pd.DataFrame(index=pd.Index(names, name='feature_id')), dtype=np.int32)
        ann.layers['baseline'], ann.layers['sham'] = base, sham
        ann.uns.update(count_scale='raw_integer_counts', source_peak_build='GRCh38', genetic_mapping_build='GRCh37')
        ann.write_h5ad(run/'multiome'/(mod+'_simulated.h5ad'), compression='gzip')
        mmwrite(str(run/'model_input'/('Gene_Cell.mtx' if mod == 'rna' else 'Peak_Cell.mtx')),
                observed.T, field='integer', symmetry='general')
        (run/'model_input'/names_file).write_text('\n'.join(names)+'\n')
        diff = (observed-base).tocoo()
        changes[mod] = dict(n_changed_entries=diff.nnz, n_changed_cells=len(np.unique(diff.row)),
                            n_program_features=len(features), nominal_log_fold=log_fold*c[mod+'_multiplier'],
                            n_cells_with_zero_counts=int((np.asarray(observed.sum(1)).ravel() == 0).sum()))
        causal_features = set(arch[key])
        for feature, loading in zip(features, loads):
            feature_table.append(dict(modality=mod, feature_index=int(feature), feature_id=names[feature],
                                      loading=float(loading), causal_feature=bool(feature in causal_features)))
    prior = sp.load_npz(shared/'model_prior.npz')
    mmwrite(str(run/'model_input/Gene_Peak.mtx'), prior, field='real', precision=17, symmetry='general')
    (run/'model_input/Cell_names.tsv').write_text('\n'.join(info.cell_id)+'\n')
    truth = info.copy()
    truth['synthetic_cell'], truth['regulatory_state_active'] = True, latent['q'] > 0
    truth['regulatory_state_activity'], truth['q'] = latent['activity'], latent['q']
    truth['susceptible'] = (latent['q'] > 0) & (c['h2'] > 0)
    truth['state_program_n_genes_assigned'] = np.where(latent['q'] > 0, ngenes, 0)
    truth.to_parquet(run/'truth/cell_truth.parquet', index=False)
    truth.groupby(['source_state', 'susceptible', 'regulatory_state_active']).size().rename('n_cells').reset_index().to_csv(run/'reports/activation_counts.tsv', sep='\t', index=False)
    pd.DataFrame(feature_table).to_parquet(run/'truth/state_program_features.parquet', index=False)
    causal = arch[abs(arch.beta_trait) > 0].copy()
    causal.to_parquet(run/'truth/causal_snps.parquet', index=False)
    causal[['gene_id', 'chr', 'tss']].to_parquet(run/'truth/causal_genes.parquet', index=False)
    causal[['peak_index', 'chr', 'peak_start', 'peak_end']].to_parquet(run/'truth/causal_peaks.parquet', index=False)
    for name in ['architecture.parquet', 'donor_genotype_truth.parquet']:
        shutil.copy2(design/name, run/'truth'/name)
    shutil.copy2(design/'genetic_delta.npz', run/'truth/latent_effects.npz')
    shutil.copy2(design/'simulated_gwas.tsv.gz', run/'gwas/simulated_gwas.tsv.gz')
    dump(run/'reports/genetics_qc.json', json.loads((design/'COMPLETE.json').read_text()))
    dump(run/'reports/multiome_qc.json', dict(n_cells=len(truth), n_activated=int((latent['q'] > 0).sum()),
        n_susceptible=int(truth.susceptible.sum()), negative_cells_equal_background=True,
        activated_by_type=truth.groupby('source_state').regulatory_state_active.sum().astype(int).to_dict(),
        modalities=changes))
    if activation is not None:
        dump(run/'truth/activation_design.json', activation)
    dump(run/'truth/truth_manifest.json', dict(replicate=rep, n_program_genes=ngenes, log_fold=log_fold,
        n_causal_genes=len(causal), n_causal_snps=len(causal),
        positive_fractions=activation['positive_fractions'] if activation else c['positive_fractions'],
        activation_selection_mode=activation['selection_mode'] if activation else 'specified_types',
        activation_selection_seed=activation['selection_seed'] if activation else None,
        primary_truth='Actual activated cells with nonzero trait genetic effects',
        fixed_copula_quantiles=True, signed_molecular_genetic_effects=True,
        n_program_genes_may_differ_from_n_causal_genes=True))
    hashes = {str(p.relative_to(run)): digest(p) for p in sorted(run.rglob('*')) if p.is_file()}
    dump(run/'run_manifest.json', dict(config=c, replicate=rep, n_program_genes=ngenes,
        log_fold=log_fold, output_sha256=hashes, model_inputs_use_truth_or_GWAS=False))
    dump(run/'SIMULATED.json', dict(success=True, n_cells=len(truth), n_activated=int((latent['q'] > 0).sum())))
    log('Generated PG%d LF%g replicate %d' % (ngenes, log_fold, rep))


def generate(c):
    root = Path(c['output_dir'])
    if not (root/'shared/genomic_manifest.json').exists():
        raise FileNotFoundError('Genomic inputs missing; run --stage prepare with --reference_dir first')
    prepare_local_ld(c)
    settings = conditions(c)
    registry = []
    for ngenes, lf in settings:
        dest = root if len(settings) == 1 else root/'conditions'/('PG%03d_LF%s' % (ngenes, format(lf, '.8g')))
        registry.append(dict(n_program_genes=ngenes, log_fold=lf, path=str(dest)))
    for rep in range(c['replicates']):
        bg = root/'shared'/('synthetic_background_rep%02d' % rep)
        if not (bg/'COMPLETE.json').exists():
            raise FileNotFoundError('Background missing; run --stage fit first: '+str(bg))
        base_rna, base_atac = sp.load_npz(bg/'rna.npz'), sp.load_npz(bg/'atac.npz')
        latent, info = dict(np.load(bg/'cell_latent.npz')), pd.read_parquet(bg/'cells.parquet')
        design = make_design(c, rep, base_rna, base_atac, latent, info)
        for entry in registry:
            generate_case(c, rep, entry['n_program_genes'], entry['log_fold'], Path(entry['path']), design)
    dump(root/'condition_registry.json', registry)
    dump(root/'SIMULATION_COMPLETE.json', dict(success=True, n_settings=len(settings), n_replicates=c['replicates'],
        n_cases=len(settings)*c['replicates'], condition_registry=registry))

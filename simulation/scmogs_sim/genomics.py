"""Project a prepared genomic scaffold onto the selected paired feature universe."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread

from .io import digest, dump, log


def read_annotation(path, columns):
    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, sep='\t')
    if not set(columns) <= set(frame):
        raise ValueError('Annotation needs columns '+','.join(columns)+': '+str(path))
    frame['chr'] = pd.to_numeric(frame.chr.astype(str).str.replace('chr', '', regex=False), errors='coerce')
    frame = frame[frame.chr.isin(range(1, 23))].copy()
    frame['chr'] = frame.chr.astype(int)
    frame[columns[0]] = frame[columns[0]].astype(str)
    return frame


def annotated_scaffold(c, ref, genes, peaks):
    """New feature coordinates are supplied explicitly; no implicit liftover."""
    from .local_ld import nearest_gene
    gt = read_annotation(c['gene_annotation'], ['gene_id', 'chr', 'tss'])
    pt = read_annotation(c['peak_annotation'], ['peak_id', 'chr', 'start', 'end'])
    if gt.gene_id.duplicated().any() or pt.peak_id.duplicated().any():
        raise ValueError('Annotation IDs must be unique; select one TSS per gene before running')
    gt['source_gene_index'], pt['source_peak_index'] = genes.get_indexer(gt.gene_id), peaks.get_indexer(pt.peak_id)
    gt, pt = gt[gt.source_gene_index >= 0].copy(), pt[pt.source_peak_index >= 0].copy()
    if not len(gt) or not len(pt): raise ValueError('Annotations do not match the input feature IDs')
    for table, cols in [(gt, ['tss']), (pt, ['start', 'end'])]:
        for col in cols:
            if not np.isfinite(table[col]).all() or (table[col] < 0).any() or (table[col] != np.floor(table[col])).any():
                raise ValueError('Annotation coordinates must be nonnegative integers')
    if (pt.end <= pt.start).any(): raise ValueError('Peak intervals must have end > start')
    rows, cols = [], []
    for ch in c['chromosomes']:
        gg, pp = gt[gt.chr == ch], pt[pt.chr == ch]
        # BP in nearest_gene is 1-based; supplied TSS and BED peaks are 0-based.
        parents = nearest_gene(((pp.start+pp.end-1)/2).to_numpy()+1,
                               gg.tss.to_numpy(), gg.source_gene_index.to_numpy(), window=150000)
        good = parents >= 0
        rows.extend(parents[good].tolist())
        cols.extend(pp.source_peak_index.to_numpy()[good].tolist())
    prior = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(genes), len(peaks)))
    if c['simulation_prior']:
        p = Path(c['simulation_prior'])
        prior = sp.load_npz(p) if p.suffix == '.npz' else sp.csr_matrix(mmread(p))
        if prior.shape != (len(genes), len(peaks)):
            raise ValueError('simulation_prior must follow input genes × peaks')
    pc, candidates = prior.tocsc(), []
    gindex = gt.set_index('source_gene_index')
    for peak in pt.itertuples():
        lo, hi = pc.indptr[peak.source_peak_index:peak.source_peak_index+2]
        ix = pc.indices[lo:hi]
        ix = np.asarray([i for i in ix if i in gindex.index and gindex.loc[i, 'chr'] == peak.chr], dtype=int)
        if not len(ix): continue
        dist = np.abs(gindex.loc[ix, 'tss'].to_numpy()-(peak.start+peak.end-1)/2)
        gene = gindex.loc[ix[np.argmin(dist)]]
        candidates.append(dict(chr=peak.chr, peak_index=peak.source_peak_index,
            gene_index=int(gene.name), gene_id=gene.gene_id, tss=int(gene.tss),
            peak_start=int(peak.start), peak_end=int(peak.end), distance=float(dist.min())))
    candidate = pd.DataFrame(candidates)
    if candidate.empty: raise ValueError('No coordinate-compatible gene–peak links')
    pool = []
    for ch in c['chromosomes']:
        vv = pd.read_parquet(ref/('reference_variants_chr%d.parquet' % ch)).sort_values('BP')
        gg = gt[gt.chr == ch]
        nearest = nearest_gene(vv.BP.to_numpy(), gg.tss.to_numpy(), gg.source_gene_index.to_numpy())
        positions = vv.BP.to_numpy()-1
        for peak in candidate[candidate.chr == ch].itertuples():
            lo, hi = np.searchsorted(positions, [peak.peak_start, peak.peak_end])
            for row in vv.iloc[np.arange(lo, hi)[nearest[lo:hi] == peak.gene_index]].itertuples():
                pool.append(dict(snp_id=row.SNP, chr=ch, bp=row.BP, A1=row.A1, A2=row.A2,
                    MAF=row.MAF, cache_column=row.cache_column, peak_index=peak.peak_index,
                    gene_index=peak.gene_index, gene_id=peak.gene_id, tss=peak.tss,
                    peak_start=peak.peak_start, peak_end=peak.peak_end, distance=peak.distance,
                    ld_block=ch*1000000+(row.BP-1)//1000000, within_gene_50kb=True))
    if not pool: raise ValueError('No reference SNPs overlap the supplied peaks within 50kb of a mapped TSS')
    return prior, gt, pd.DataFrame(pool).sort_values(['chr', 'bp', 'distance']).drop_duplicates('snp_id').reset_index(drop=True)


def project_prior(matrix, old_genes, old_peaks, genes, peaks):
    coo = matrix.tocoo()
    gi, pi = genes.get_indexer(old_genes), peaks.get_indexer(old_peaks)
    good = (gi[coo.row] >= 0) & (pi[coo.col] >= 0)
    return sp.csr_matrix((coo.data[good], (gi[coo.row[good]], pi[coo.col[good]])), shape=(len(genes), len(peaks)))


def prepare_genomics(c):
    shared = Path(c['output_dir'])/'shared'
    ref = Path(c['reference_dir'])
    genes = pd.Index((shared/'Gene_names.tsv').read_text().splitlines())
    peaks = pd.Index((shared/'Peak_names.tsv').read_text().splitlines())
    custom = bool(c['gene_annotation'])
    if custom:
        prior, table, pool = annotated_scaffold(c, ref, genes, peaks)
        rgenes = pd.Index([])
    else:
        rgenes = pd.Index((ref/'Gene_names.tsv').read_text().splitlines())
        rpeaks = pd.Index((ref/'Peak_names.tsv').read_text().splitlines())
        if not rgenes.is_unique or not rpeaks.is_unique:
            raise ValueError('Reference feature identifiers must be unique')
        prior = project_prior(sp.load_npz(ref/'gene_peak_prior.npz'), rgenes, rpeaks, genes, peaks)
    if not prior.nnz:
        raise ValueError('No joint genomic features overlap the reference; supply a scaffold matching your gene IDs and peak coordinates')
    if not np.isfinite(prior.data).all() or (prior.data < 0).any():
        raise ValueError('Simulator gene–peak prior must be finite and nonnegative')
    sp.save_npz(shared/'simulation_prior.npz', prior)
    # The simulator uses its generic prior. The learner receives a separate prior.
    if c['gene_peak_prior']:
        path = Path(c['gene_peak_prior'])
        model = sp.load_npz(path) if path.suffix == '.npz' else sp.csr_matrix(mmread(path))
        if model.shape != prior.shape:
            raise ValueError('gene_peak_prior must follow the input RNA gene × ATAC peak order')
        model_source = str(path)
    else:
        package = Path(__file__).resolve().parents[2]
        example = package/'Data_example'/'Tutorial 1'/'model_example'
        if not example.is_dir():
            example = package/'Data_example'
        model = prior.copy()
        model_source = 'Projected generic genomic prior; supply --gene_peak_prior for your own MAESTRO prior'
        example_prior = example/'Gene_Peak.mtx'
        if not custom and all((example/name).is_file() for name in
                              ('Gene_names.tsv', 'Peak_names.tsv', 'Gene_Peak.mtx')):
            egenes = pd.Index((example/'Gene_names.tsv').read_text().splitlines())
            epeaks = pd.Index((example/'Peak_names.tsv').read_text().splitlines())
            if genes.equals(egenes) and peaks.equals(epeaks):
                model = sp.csr_matrix(mmread(example_prior))
                model_source = 'Bundled matching MAESTRO prior (%s)' % example_prior.relative_to(package)
    if not np.isfinite(model.data).all() or (model.data < 0).any() or not model.nnz:
        raise ValueError('The model gene–peak prior must be finite, nonnegative and nonempty')
    sp.save_npz(shared/'model_prior.npz', model)
    pc = prior.tocsc()
    parents = np.full(len(peaks), -1, dtype=int)
    for peak in np.flatnonzero(np.diff(pc.indptr)):
        lo, hi = pc.indptr[peak:peak+2]
        parents[peak] = pc.indices[lo+np.argmax(pc.data[lo:hi])]
    np.save(shared/'peak_parent_gene.npy', parents)
    if not custom:
        table = pd.read_parquet(ref/'genes_GRCh37.parquet')
        table['source_gene_index'] = genes.get_indexer(table.gene_id)
        table = table[table.source_gene_index >= 0].copy()
    table.to_parquet(shared/'genes_GRCh37.parquet', index=False)
    if not custom:
        pool = pd.read_parquet(ref/'causal_candidate_pool.parquet')
        # Reindex by names, never assume that a new dataset has the old matrix order.
        pool['gene_index'] = genes.get_indexer(rgenes[pool.gene_index])
        pool['peak_index'] = peaks.get_indexer(rpeaks[pool.peak_index])
    pool = pool[(pool.gene_index >= 0) & (pool.peak_index >= 0) & pool.within_gene_50kb
                & pool.chr.isin(c['chromosomes'])].copy().reset_index(drop=True)
    # The source study's program peaks must include the selected causal peak.
    pool = pool[parents[pool.peak_index] == pool.gene_index].reset_index(drop=True)
    if pool.gene_id.nunique() < c['n_causal_genes']:
        raise ValueError('Insufficient mapped causal genes in this input/reference overlap')
    pool.to_parquet(shared/'causal_candidate_pool.parquet', index=False)
    files = ['reference_fam.tsv']
    files += ['reference_X_chr%d.npy' % ch for ch in c['chromosomes']]
    files += ['reference_variants_chr%d.parquet' % ch for ch in c['chromosomes']]
    for name in files:
        source, target = (ref/name).resolve(), shared/name
        if not source.is_file(): raise FileNotFoundError(source)
        if not target.exists(): target.symlink_to(source)
        if target.resolve() != source:
            raise ValueError('Conflicting genomic reference: '+str(target))
    # Reuse matched LD only when it has exactly the requested gene universe and SNPs.
    local = ref/'local_ld'
    if not custom and (local/'COMPLETE.json').exists() and genes.equals(rgenes) and c['chromosomes'] == list(range(1, 23)):
        target = shared/'local_ld'
        if not target.exists(): target.symlink_to(local.resolve(), target_is_directory=True)
    dump(shared/'genomic_manifest.json', dict(success=True, reference_dir=str(ref),
        n_genes=len(genes), n_peaks=len(peaks), n_candidate_variants=len(pool),
        n_candidate_genes=int(pool.gene_id.nunique()), model_prior_source=model_source,
        genome_build_GWAS='GRCh37', peak_identifiers_build='GRCh38',
        reference_files={name: dict(path=str((shared/name).resolve()), bytes=(shared/name).stat().st_size) for name in files},
        source_candidate_pool_sha256=digest(ref/'causal_candidate_pool.parquet') if not custom else None,
        source_genes_sha256=digest(c['gene_annotation'] if custom else ref/'genes_GRCh37.parquet'),
        custom_annotations=custom,
        unknown_feature_policy='Kept as measured features; excluded from causal architecture when unmapped',
        source_files_modified=False))
    log('Prepared projected genomic mappings and read-only genotype reference links')

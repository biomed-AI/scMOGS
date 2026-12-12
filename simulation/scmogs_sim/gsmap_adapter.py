"""Expose matched simulation LD in the file layout required by gsMap quick."""
from pathlib import Path


def prepare_quick_resource(reference, output):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from .io import digest, dump

    reference, output = Path(reference).resolve(), Path(output).resolve()
    sources = [reference / name for name in [
        'snp_gene_weights.h5ad', 'baseline.parquet', 'regression_snps.parquet'
    ]]
    signature = {p.name: digest(p) for p in sources}
    complete = output / 'COMPLETE.json'
    if complete.exists():
        import json
        if json.loads(complete.read_text())['source_sha256'] != signature:
            raise ValueError('Matched LD changed; select a fresh analysis directory')
        return output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Incomplete quick-mode adapter; select a fresh analysis directory')
    ann = ad.read_h5ad(sources[0], backed='r')
    try:
        ids = ann.obs_names.copy()
        n_genes = ann.n_vars
        if not ids.is_unique or not ann.var_names.is_unique:
            raise ValueError('Matched LD SNP/gene identifiers must be unique')
    finally:
        ann.file.close()
    baseline = pd.read_parquet(sources[1]).set_index('SNP')
    meta = pd.read_parquet(sources[2]).set_index('SNP')
    if not baseline.index.is_unique or not meta.index.is_unique:
        raise ValueError('Matched LD baseline/position SNPs must be unique')
    baseline, meta = baseline.loc[ids], meta.loc[ids]
    order = np.lexsort((meta.BP.to_numpy(), meta.CHR.to_numpy()))
    if not np.array_equal(order, np.arange(len(ids))) or not meta.CHR.isin(range(1, 23)).all():
        raise ValueError('Matched LD must be sorted by human autosome and position')
    if not np.isfinite(baseline[['all_gene', 'base']]).all().all() or (baseline.base <= 0).any():
        raise ValueError('Matched LD baseline must be finite with positive regression weights')
    for directory in ['quick_mode/baseline', 'quick_mode/SNP_gene_pair',
                      'LDSC_resource/weights_hm3_no_hla']:
        (output / directory).mkdir(parents=True, exist_ok=True)
    (output / 'quick_mode/snp_gene_weight_matrix.h5ad').symlink_to(sources[0])
    for chrom in range(1, 23):
        use = meta.CHR.eq(chrom)
        baseline.loc[use, ['all_gene', 'base']].reset_index().to_feather(
            output / ('quick_mode/baseline/baseline.%d.l2.ldscore.feather' % chrom))
        meta.loc[use, ['CHR', 'BP']].reset_index().to_feather(
            output / ('quick_mode/SNP_gene_pair/SNP_gene_pair_chr%d.feather' % chrom))
        weights = meta.loc[use, ['CHR', 'BP']].copy()
        weights['L2'] = baseline.loc[use, 'base']
        weights.reset_index().to_csv(
            output / ('LDSC_resource/weights_hm3_no_hla/weights.%d.l2.ldscore.gz' % chrom),
            sep='\t', index=False, compression='gzip')
    dump(complete, dict(
        success=True, source_sha256=signature, n_snps=len(ids), n_genes=n_genes,
        LD='Original empirical within-1Mb-bin SNP–gene LD; file layout adapted only',
        regression_weights='Original matched base LD scores',
        jackknife='Selected by official gsMap regression; equal SNP-count blocks',
    ))
    return output

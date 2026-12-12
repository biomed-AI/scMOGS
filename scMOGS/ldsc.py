"""Input/output adapter for official gsMap 1.73.5 quick-mode S-LDSC.

LD multiplication, GWAS filtering, regression and jackknife are executed by
gsMap. This module validates inputs and adds BH correction to its raw output.
"""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import time


def dump_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


@contextmanager
def result_lock(path):
    with path.open('x'):
        pass
    try:
        yield
    finally:
        path.unlink()


def bh_adjust(p):
    import numpy as np
    p = np.asarray(p, dtype=float)
    if not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('BH correction requires finite P-values between zero and one')
    order = np.argsort(p, kind='mergesort')
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1)
    return adjusted


def link_reference(destination, source):
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() and destination.resolve() == source.resolve():
            return
        raise FileExistsError(
            'Existing LD resource differs from the requested quick-mode link: '
            + str(destination) + '. Use a separate score work directory.'
        )
    destination.symlink_to(source.resolve(), target_is_directory=True)


def source_hash(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def run_gsmap_quick(args):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.ipc as ipc
    from scipy.stats import norm
    from threadpoolctl import threadpool_limits
    import gsMap.spatial_ldsc_multiple_sumstats as spatial
    import gsMap.utils.jackknife as jackknife
    import gsMap.utils.regression_read as regression_read
    from gsMap.config import SpatialLDSCConfig

    installed_version = version('gsMap')
    if installed_version != '1.73.5':
        raise RuntimeError('This adapter requires gsMap==1.73.5; found ' + installed_version)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('scMOGS.ldsc')
    if args.device is not None:
        logger.info('--device is a compatibility option; gsMap quick regression uses CPU.')
    work = Path(args.workdir).resolve()
    root = work / args.sample_name
    resource = Path(args.resource_dir).resolve()
    quick = resource / 'quick_mode'
    score = root / 'latent_to_gene' / (args.sample_name + '_gene_marker_score.feather')
    gwas = Path(args.sumstats_file).resolve()
    weight_matrix = quick / 'snp_gene_weight_matrix.h5ad'
    for path in [score, gwas, weight_matrix]:
        if not path.is_file():
            raise FileNotFoundError(path)
    for chrom in range(1, 23):
        for path in [quick / 'baseline' / ('baseline.%d.l2.ldscore.feather' % chrom),
                     quick / 'SNP_gene_pair' / ('SNP_gene_pair_chr%d.feather' % chrom),
                     resource / 'LDSC_resource/weights_hm3_no_hla' / ('weights.%d.l2.ldscore.gz' % chrom)]:
            if not path.is_file():
                raise FileNotFoundError(path)
    with pa.memory_map(str(score), 'r') as handle:
        fields = ipc.open_file(handle).schema.names
    if len(fields) < 2 or fields[0] != 'HUMAN_GENE_SYM' or len(set(fields)) != len(fields):
        raise ValueError('CGS must contain HUMAN_GENE_SYM followed by unique cell IDs')
    genes = pd.Index(pd.read_feather(score, columns=['HUMAN_GENE_SYM']).iloc[:, 0])
    if not genes.is_unique or genes.isna().any():
        raise ValueError('CGS gene symbols must be unique and nonmissing')
    ann = ad.read_h5ad(weight_matrix, backed='r')
    try:
        common_genes = genes.intersection(ann.var_names)
        if not len(common_genes) or not ann.obs_names.is_unique or not ann.var_names.is_unique:
            raise ValueError('LD reference IDs must be unique and overlap CGS genes')
        baseline_snps = []
        for chrom in range(1, 23):
            frame = pd.read_feather(quick / 'baseline' / ('baseline.%d.l2.ldscore.feather' % chrom))
            if set(frame.columns) != {'SNP', 'all_gene', 'base'}:
                raise ValueError('Quick-mode baseline must contain SNP, all_gene and base only')
            baseline_snps.extend(frame.SNP.astype(str))
        if not pd.Index(baseline_snps).equals(ann.obs_names):
            raise ValueError('Quick-mode baseline SNP order must match the SNP–gene LD matrix')
        n_reference_snps = len(ann.obs_names)
    finally:
        ann.file.close()
    output_dir = root / 'spatial_ldsc'
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.sample_name + '_' + args.trait_name
    raw_path = output_dir / (prefix + '.csv.gz')
    fdr_path = output_dir / (prefix + '_fdr.csv.gz')
    validation_path = output_dir / (prefix + '_gsMap_quick_validation.json')
    summary_path = output_dir / (prefix + '_summary.json')
    started = time.monotonic()
    with result_lock(output_dir / (prefix + '.lock')):
        for path in [raw_path, fdr_path, validation_path, summary_path]:
            if path.exists():
                raise FileExistsError('Result already exists; choose a new workdir: ' + str(path))
        ld_dir = root / 'generate_ldscore'
        ld_dir.mkdir(parents=True, exist_ok=True)
        for name in ['baseline', 'SNP_gene_pair']:
            link_reference(ld_dir / name, quick / name)
        config = SpatialLDSCConfig(
            workdir=str(work), sample_name=args.sample_name, trait_name=args.trait_name,
            sumstats_file=str(gwas),
            w_file=str(resource / 'LDSC_resource/weights_hm3_no_hla/weights.'),
            n_blocks=args.n_blocks, chisq_max=args.chisq_max, num_processes=args.threads,
            use_additional_baseline_annotation=False, ldscore_save_format='quick_mode',
            spots_per_chunk_quick_mode=args.cell_chunk,
            snp_gene_weight_adata_path=str(weight_matrix),
        )
        logger.info('Running official gsMap %s quick_mode for %d cells', installed_version, len(fields)-1)
        with threadpool_limits(limits=1):
            spatial.run_spatial_ldsc(config)
        result = pd.read_csv(raw_path, dtype={'spot': str})
        expected_cells = pd.Index(fields[1:])
        if not result.spot.is_unique or set(result.spot) != set(expected_cells):
            missing = expected_cells.difference(result.spot).tolist()
            raise ValueError('gsMap did not return exactly all cells; BH output withheld. Missing: ' + str(missing[:20]))
        result = result.set_index('spot').loc[expected_cells].rename_axis('spot').reset_index()
        if not np.isfinite(result[['beta', 'se', 'z', 'p']]).all().all() or (result.se <= 0).any():
            raise ValueError('gsMap returned nonfinite statistics or nonpositive standard errors')
        np.testing.assert_allclose(result.z, result.beta / result.se, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(result.p, np.clip(norm.sf(result.z), 1e-300, 1), rtol=1e-7, atol=1e-14)
        result['fdr_adjusted_p'] = bh_adjust(result.p)
        result['significant'] = result.fdr_adjusted_p < .1
        temporary = fdr_path.with_name(fdr_path.name + '.tmp.gz')
        result.to_csv(temporary, index=False, compression='gzip')
        temporary.replace(fdr_path)
        validation = dict(
            success=True, backend='gsMap quick_mode', gsmap_version=installed_version,
            n_expected_cells=len(expected_cells), n_returned_cells=len(result),
            exact_cell_set=True, finite_statistics=True, positive_standard_errors=True,
            Z_equals_beta_over_SE=True, P_matches_one_sided_normal=True,
            BH_scope='All input cells in this dataset–trait pair',
            source_sha256={
                'spatial_ldsc_multiple_sumstats.py': source_hash(spatial),
                'utils/jackknife.py': source_hash(jackknife),
                'utils/regression_read.py': source_hash(regression_read),
            },
        )
        dump_json(validation_path, validation)
        dump_json(summary_path, dict(
            backend='gsMap quick_mode', gsmap_version=installed_version,
            n_cells=len(result), n_scored_genes=len(common_genes),
            n_reference_snps=n_reference_snps,
            background_annotations=['all_gene', 'base', 'intercept'],
            jackknife_blocks=args.n_blocks, jackknife_partition='Equal SNP-count blocks (official gsMap)',
            chisq_filter=args.chisq_max, statistic='Signed beta / gsMap jackknife SE',
            p_value='One-sided standard-normal survival function',
            multiple_testing=validation['BH_scope'], null_calibration=None,
            n_P_lt_0_05=int((result.p < .05).sum()), n_FDR_lt_0_1=int(result.significant.sum()),
            elapsed_seconds=time.monotonic()-started,
        ))
    print('gsMap quick S-LDSC results saved to', fdr_path, flush=True)

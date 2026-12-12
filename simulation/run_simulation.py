"""Configurable scDesign3 multi-omics and genetically coupled GWAS simulation."""
import argparse
import json
import math
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent.parent
DEFAULTS = dict(
    rna_h5ad=str(PACKAGE/'Data_example/Tutorial 1/scDesign3_reference/rna.h5ad'),
    atac_h5ad=str(PACKAGE/'Data_example/Tutorial 1/scDesign3_reference/atac.h5ad'),
    cell_type_key='cell_type', counts_layer=None, reference_dir=None,
    gene_peak_prior=None, gene_annotation=None, peak_annotation=None,
    simulation_prior=None, blocks_file=None, fit_cache=None, rscript='Rscript',
    n_cells=2000, n_pseudo_donors=40, replicates=1, seed=20261030,
    fit_seed=20261030, n_fit_per_type_max=600, block_size=256,
    cell_types=None, positive_fractions=None, n_activated_types=3,
    activation_fractions=[0.7, 0.8, 0.9],
    n_program_genes=200,
    n_causal_genes=50, log_fold=1.0, rna_multiplier=1.0, atac_multiplier=1.0,
    h2=0.05, n_gwas=200000, min_detection=0.01, min_separation_bp=1000000,
    activity_log_sd=0.25, activity_min=0.5, activity_max=1.6,
    loading_min=0.8, loading_max=1.2, molecular_log_effect=0.34657359027997264,
    chromosomes=list(range(1, 23)), program_gene_scan=None, log_fold_scan=None,
    workers=4, cores_per_worker=1,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', help='Reuse a saved simulation_config.json; CLI values override it')
    p.add_argument('--stage', choices=['prepare', 'fit', 'generate', 'all'], default='all')
    p.add_argument('--output_dir', help='New directory for this experiment')
    for name in ['rna_h5ad', 'atac_h5ad', 'cell_type_key', 'counts_layer', 'reference_dir',
                 'gene_peak_prior', 'gene_annotation', 'peak_annotation', 'simulation_prior',
                 'blocks_file', 'fit_cache', 'rscript']:
        p.add_argument('--'+name)
    for name in ['n_cells', 'n_pseudo_donors', 'replicates', 'seed', 'fit_seed',
                 'n_fit_per_type_max', 'block_size', 'n_program_genes', 'n_gwas',
                 'min_separation_bp', 'workers', 'cores_per_worker']:
        p.add_argument('--'+name, type=int)
    p.add_argument('--n_causal_genes', '--n_causal_snps', dest='n_causal_genes', type=int,
                   help='One causal SNP per distinct causal gene; default 50')
    for name in ['log_fold', 'rna_multiplier', 'atac_multiplier', 'h2', 'min_detection',
                 'activity_log_sd', 'activity_min', 'activity_max', 'loading_min',
                 'loading_max', 'molecular_log_effect']:
        p.add_argument('--'+name, type=float)
    p.add_argument('--cell_types', nargs='+', help='Types to fit/simulate; equal numbers per type')
    p.add_argument('--n_activated_types', type=int,
                   help='Number of distinct randomly selected activated cell types; default: 3')
    p.add_argument('--activation_fractions', nargs='+', type=float,
                   help='One fraction per randomly selected type, in draw order; default: 0.7 0.8 0.9')
    p.add_argument('--positive_fractions',
                   help='Optional JSON object/file overriding random selection with explicitly named types')
    p.add_argument('--chromosomes', nargs='+', type=int)
    p.add_argument('--program_gene_scan', nargs='+', type=int, help='PG scan at the specified log_fold')
    p.add_argument('--log_fold_scan', nargs='+', type=float, help='LF scan at the specified n_program_genes')
    p.add_argument('--block', type=int, help='Fit just one prepared block (for checking the R environment)')
    return p


def main():
    p = parser()
    args = p.parse_args()
    c = dict(DEFAULTS)
    if args.config:
        c.update(json.loads(Path(args.config).read_text()))
    for key in c.keys() | {'output_dir'}:
        value = getattr(args, key, None)
        if value is not None:
            c[key] = value
    if not c.get('output_dir'):
        p.error('Specify --output_dir or a saved --config')
    for key in ['output_dir', 'rna_h5ad', 'atac_h5ad', 'reference_dir', 'gene_peak_prior',
                'gene_annotation', 'peak_annotation', 'simulation_prior', 'blocks_file', 'fit_cache']:
        if c.get(key):
            c[key] = str(Path(c[key]).expanduser().resolve())
    output = Path(c['output_dir'])
    if c['reference_dir']:
        reference = Path(c['reference_dir'])
        if output == reference or output in reference.parents or reference in output.parents:
            p.error('Keep output_dir separate from reference_dir and its ancestors/children')
    if output == PACKAGE or any(output == Path(c[k]).parent for k in ['rna_h5ad', 'atac_h5ad']):
        p.error('Choose an output_dir separate from the code and fitting input directories')
    if isinstance(c['positive_fractions'], str):
        value = c['positive_fractions']
        c['positive_fractions'] = json.loads(value if value.lstrip().startswith('{') else Path(value).read_text())
    for key in ['n_cells', 'n_pseudo_donors', 'replicates', 'n_fit_per_type_max', 'block_size',
                'n_program_genes', 'n_causal_genes', 'n_gwas', 'workers', 'cores_per_worker']:
        if c[key] < 1:
            p.error(key+' must be positive')
    if not (0 <= c['h2'] < 1 and 0 <= c['min_detection'] <= 1):
        p.error('Require 0 <= h2 < 1 and 0 <= min_detection <= 1')
    if c['min_separation_bp'] < 1000000:
        p.error('Independent 1-Mb bins require min_separation_bp >= 1000000')
    if min(c['log_fold'], c['rna_multiplier'], c['atac_multiplier']) < 0:
        p.error('Log-fold and modality multipliers must be nonnegative')
    if not (0 < c['activity_min'] <= c['activity_max'] and c['activity_log_sd'] >= 0
            and 0 < c['loading_min'] <= c['loading_max'] and c['molecular_log_effect'] > 0):
        p.error('Invalid activity/loading/molecular-effect parameters')
    if (not isinstance(c['n_activated_types'], int) or isinstance(c['n_activated_types'], bool)
            or c['n_activated_types'] < 1):
        p.error('n_activated_types must be a positive integer')
    if (not isinstance(c['activation_fractions'], list) or not c['activation_fractions']
            or any(not isinstance(f, (int, float)) or not math.isfinite(f) or not 0 < f <= 1
                   for f in c['activation_fractions'])):
        p.error('activation_fractions must contain finite fractions in (0,1]')
    if c['positive_fractions'] is None and len(c['activation_fractions']) != c['n_activated_types']:
        p.error('Provide exactly n_activated_types values for activation_fractions')
    if c['positive_fractions'] is not None:
        if (not isinstance(c['positive_fractions'], dict) or not c['positive_fractions']
                or any(not isinstance(name, str) or not isinstance(f, (int, float))
                       or not math.isfinite(f) or not 0 <= f <= 1
                       for name, f in c['positive_fractions'].items())):
            p.error('positive_fractions must be a nonempty JSON object with finite values in [0,1]')
    c['chromosomes'] = sorted(set(c['chromosomes']))
    if not c['chromosomes'] or not set(c['chromosomes']) <= set(range(1, 23)):
        p.error('chromosomes must be selected from 1..22')
    if c['program_gene_scan'] and min(c['program_gene_scan']) < 1:
        p.error('program_gene_scan values must be positive')
    if c['log_fold_scan'] and min(c['log_fold_scan']) < 0:
        p.error('log_fold_scan values must be nonnegative')
    if args.stage in ['generate', 'all'] and not c['reference_dir']:
        p.error('--reference_dir is required for genetic/GWAS simulation')
    if bool(c['gene_annotation']) != bool(c['peak_annotation']):
        p.error('Provide both --gene_annotation and --peak_annotation (GRCh37, 0-based)')
    if c['simulation_prior'] and not c['gene_annotation']:
        p.error('--simulation_prior requires explicit gene/peak annotations')
    if args.block is not None and (args.stage != 'fit' or args.block < 0):
        p.error('--block is a nonnegative index for --stage fit')
    from scmogs_sim.io import dump, lock
    from scmogs_sim.prepare import prepare
    from scmogs_sim.scdesign3 import fit_and_assemble
    from scmogs_sim.generate import generate
    root = Path(c['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    # Never let concurrent stages or a new configuration silently reuse old results.
    with lock(root/'.simulation.lock'):
        saved = root/'simulation_config.json'
        if saved.exists():
            previous = dict(DEFAULTS)
            previous.update(json.loads(saved.read_text()))
            if previous != c:
                raise ValueError('This output_dir has a different configuration; choose a new output_dir')
        dump(saved, c)
        if args.stage in ['prepare', 'fit', 'all']:
            prepare(c)
        if args.stage in ['fit', 'all']:
            fit_and_assemble(c, only_block=args.block)
        if args.stage in ['generate', 'all']:
            generate(c)
    print('Completed stage:', args.stage, 'Output:', root, flush=True)


if __name__ == '__main__':
    main()

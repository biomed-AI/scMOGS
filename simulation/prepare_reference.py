"""Export an existing matched simulation scaffold without changing its source."""
import argparse
import shutil
from pathlib import Path

from scmogs_sim.io import digest, dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source_dir', required=True, help='Existing shared directory of the source simulation')
    p.add_argument('--output_dir', required=True, help='New reference directory')
    p.add_argument('--mode', choices=['copy', 'link'], default='copy', help='copy is portable; link is for this machine only')
    args = p.parse_args()
    source, dest = Path(args.source_dir).resolve(), Path(args.output_dir).resolve()
    if dest == source or source in dest.parents or dest in source.parents:
        p.error('output_dir must be separate from source_dir')
    files = ['Gene_names.tsv', 'Peak_names.tsv', 'gene_peak_prior.npz', 'genes_GRCh37.parquet',
             'peaks_GRCh37.parquet', 'causal_candidate_pool.parquet', 'reference_fam.tsv']
    files += ['reference_X_chr%d.npy' % ch for ch in range(1, 23)]
    files += ['reference_variants_chr%d.parquet' % ch for ch in range(1, 23)]
    files += ['local_ld/'+f for f in ['snp_gene_weights.h5ad', 'baseline.parquet', 'regression_snps.parquet', 'COMPLETE.json']]
    for name in files:
        if not (source/name).is_file(): raise FileNotFoundError(source/name)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in files:
        original, target = (source/name).resolve(), dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = digest(original)
        if target.exists():
            if digest(target) != expected: raise ValueError('Conflicting reference file: '+str(target))
        elif args.mode == 'copy':
            shutil.copy2(original, target)
        else:
            target.symlink_to(original)
        if digest(target) != expected: raise IOError('Reference copy failed: '+str(target))
        manifest[name] = dict(sha256=expected, bytes=target.stat().st_size)
        print('Prepared', name, flush=True)
    dump(dest/'REFERENCE_MANIFEST.json', dict(success=True, source_dir=str(source), mode=args.mode,
        genome_build='GRCh37', peak_name_build='GRCh38', files=manifest,
        reference_individuals=sum(1 for line in (dest/'reference_fam.tsv').open()), LD='Empirical within-bin LD, independent 1Mb bins',
        genotypes='Per-SNP centered, sample-SD standardized; A1 dosage', source_files_modified=False))


if __name__ == '__main__':
    main()

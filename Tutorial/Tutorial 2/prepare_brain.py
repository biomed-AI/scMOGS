"""Prepare the paired GSE207334 brain counts for the scMOGS tutorial.

The default entry point extracts the exact bundled QC inputs. The optional
raw entry point downloads the five GEO matrices/metadata files and repeats
the recorded count QC and MAESTRO Enhanced prior construction.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import urllib.request
from pathlib import Path

SAMPLES = {
    '2RT00374N': 'HSB6195', 'RT00382N': 'HSB5871',
    'RT00383N': 'HSB8050', 'RT00385N': 'HSB6154', 'RT00390N': 'HSB8073',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def extract_bundled(data, output):
    """Validate checksums before extraction; never overwrite unrelated inputs."""
    source = data / 'scMOGS_input'
    manifest = json.loads((data / 'MANIFEST.json').read_text())
    inputs = ['Gene_Cell.mtx.gz', 'Peak_Cell.mtx.gz', 'Gene_Peak.mtx.gz',
              'Gene_names.tsv', 'Peak_names.tsv', 'Cell_names.tsv', 'Cell_metadata.tsv.gz']
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'INPUT_COMPLETE.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous.get('source_files') != {name: manifest['files']['scMOGS_input/' + name] for name in inputs}:
            raise ValueError('Input manifest changed; choose a new output directory.')
        if all((output / name).is_file() and digest(output / name) == sha
               for name, sha in previous['output_sha256'].items()):
            print('Verified existing extracted inputs.', flush=True)
            return
        raise ValueError('Previously extracted files changed; choose a new output directory.')
    for name in inputs:
        path = source / name
        spec = manifest['files']['scMOGS_input/' + name]
        if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
            raise ValueError('Checksum mismatch: ' + name)
    hashes = {}
    for name in inputs:
        unpack = name.endswith('.mtx.gz')
        target = output / (name[:-3] if unpack else name)
        if target.exists():
            raise FileExistsError('Choose a new input output directory: ' + target.name)
        tmp = target.with_name(target.name + '.partial')
        print('Preparing ' + target.name + ' ...', flush=True)
        if unpack:
            with gzip.open(source / name, 'rb') as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        else:
            shutil.copy2(source / name, tmp)
        tmp.replace(target)
        hashes[target.name] = digest(target)
        print('Saved %s (%.1f MB)' % (target.name, target.stat().st_size / 1e6), flush=True)
    dump(marker, dict(success=True, mode='exact_bundled_QC_counts',
         n_cells=40719, n_genes=18631, n_peaks=169061,
         source_files={name: manifest['files']['scMOGS_input/' + name] for name in inputs},
         output_sha256=hashes))


def download_raw(data, raw):
    raw.mkdir(parents=True, exist_ok=True)
    files = json.loads((data / 'GEO_download_manifest.json').read_text())['files']
    for item in files:
        path = raw / item['name']
        if not path.exists():
            print('Downloading ' + item['name'], flush=True)
            temp = path.with_name(path.name + '.partial')
            request = urllib.request.Request(item['url'], headers={'User-Agent': 'scMOGS tutorial'})
            with urllib.request.urlopen(request, timeout=120) as src, temp.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            if temp.stat().st_size != item['expected_bytes']:
                raise ValueError('Incomplete GEO download: ' + item['name'])
            temp.replace(path)
        if path.stat().st_size != item['expected_bytes']:
            raise ValueError('Unexpected GEO file size: ' + item['name'])
        # Reading to EOF also verifies the gzip CRC.
        with gzip.open(path, 'rb') as handle:
            for _ in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                pass
        print('Verified ' + item['name'], flush=True)


def rebuild_raw(data, raw, output, prior_workers=3):
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from scipy.io import mmread, mmwrite
    from concurrent.futures import ProcessPoolExecutor
    from threadpoolctl import threadpool_limits

    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use an empty directory for a fresh raw-data preparation.')
    output.mkdir(parents=True, exist_ok=True)
    reports = output / 'reports'
    reports.mkdir()
    obs = pd.read_csv(raw / 'GSE207334_Multiome_cell_meta.txt.gz', sep='\t').set_index('barcode')
    obs.index = obs.index.astype(str).rename('cell_id')
    genes = pd.Index(pd.read_csv(raw / 'GSE207334_Multiome_rna_genes.txt.gz', header=None)[0].astype(str))
    peaks = pd.Index(pd.read_csv(raw / 'GSE207334_Multiome_atac_peaks.txt.gz', header=None)[0].astype(str))
    if len(obs) != 56938 or set(obs.samplename) != set(SAMPLES):
        raise ValueError('Unexpected GSE207334 cell metadata.')
    if not all(index.is_unique for index in [obs.index, genes, peaks]):
        raise ValueError('Cell and feature identifiers must be unique.')
    matrices = []
    with threadpool_limits(limits=2):
        for name, identifiers, total, detected in [
            ('rna', genes, 'nCount_ARCRNA', 'nFeature_ARCRNA'),
            ('atac', peaks, 'nCount_peaks', 'nFeature_peaks')]:
            print('Reading published %s counts ...' % name, flush=True)
            x = mmread(raw / ('GSE207334_Multiome_' + name + '_counts.mtx.gz')).tocsr()
            x.sum_duplicates(); x.eliminate_zeros(); x.sort_indices()
            if x.shape != (len(identifiers), len(obs)):
                raise ValueError('Unexpected raw matrix shape.')
            if not (np.isfinite(x.data).all() and (x.data > 0).all()
                    and np.equal(x.data, np.round(x.data)).all()):
                raise ValueError('Raw matrices must contain nonnegative integer counts.')
            np.testing.assert_array_equal(np.asarray(x.sum(0)).ravel(), obs[total].to_numpy())
            np.testing.assert_array_equal(x.getnnz(0), obs[detected].to_numpy())
            matrices.append(x.astype(np.int32))
    rna, atac = matrices
    parts = peaks.to_series(index=np.arange(len(peaks))).str.extract(r'^(chr[^-]+)-(\d+)-(\d+)$')
    if parts.isna().any().any():
        raise ValueError('Unexpected raw peak identifier format.')
    standard = ['chr' + str(i) for i in range(1, 23)] + ['chrX', 'chrY']
    valid = parts[0].isin(standard) & parts[1].astype(int).ge(0) & parts[2].astype(int).gt(parts[1].astype(int))
    obs['rna_total_umis'] = np.asarray(rna.sum(0)).ravel()
    obs['rna_detected_genes'] = rna.getnnz(0)
    obs['rna_mito_fraction'] = np.asarray(rna[genes.str.startswith('MT-')].sum(0)).ravel() / np.maximum(obs.rna_total_umis, 1)
    obs['standard_chromosome_ATAC_peak_counts'] = np.asarray(atac[valid.to_numpy()].sum(0)).ravel()
    criteria = dict(author_ATAC_QC=obs.ATAC_QC.eq(1), RNA_genes=obs.rna_detected_genes.ge(500),
                    RNA_UMI=obs.rna_total_umis.ge(1000), RNA_mito=obs.rna_mito_fraction.le(0.05),
                    positive_ATAC=obs.standard_chromosome_ATAC_peak_counts.gt(0))
    keep = np.ones(len(obs), dtype=bool)
    steps = [dict(step='published_paired_cells', retained=int(keep.sum()), removed=0)]
    for name, selection in criteria.items():
        previous = int(keep.sum()); keep &= selection.to_numpy()
        steps.append(dict(step=name, retained=int(keep.sum()), removed=previous-int(keep.sum())))
    pd.DataFrame(steps).to_csv(reports / 'QC_filter_steps.csv', index=False)
    obs = obs.loc[keep].rename(columns={'subclass': 'author_subclass'}).copy()
    obs['cell_type'] = obs.author_subclass
    obs['library'] = obs.samplename
    obs['donor'] = obs.samplename.map(SAMPLES)
    rna, atac = rna[:, keep].tocsr(), atac[:, keep].tocsr()
    annotation = pd.read_csv(data / 'MAESTRO/data/GRCh38.refgenes.genescore.adjusted.tsv', sep='\t', keep_default_na=False)
    gene_keep = (rna.getnnz(1) >= 3) & genes.isin(annotation.name2)
    peak_keep = valid.to_numpy() & (atac.getnnz(1) >= 3)
    rna, atac = rna[gene_keep], atac[peak_keep]
    genes = genes[gene_keep]
    selected = parts.loc[peak_keep]
    peaks = pd.Index(selected[0] + ':' + selected[1] + '-' + selected[2])
    if (rna.shape, atac.shape) != ((18631, 40719), (169061, 40719)):
        raise ValueError('Rebuilt QC dimensions differ from the recorded experiment.')
    for name, ids in [('Cell', obs.index), ('Gene', genes), ('Peak', peaks)]:
        (output / (name + '_names.tsv')).write_text('\n'.join(ids) + '\n')
    obs.to_csv(output / 'Cell_metadata.tsv.gz', sep='\t')
    with threadpool_limits(limits=2):
        for name, value in [('Gene_Cell.mtx', rna), ('Peak_Cell.mtx', atac)]:
            print('Writing ' + name, flush=True)
            mmwrite(output / name, value, field='integer', symmetry='general')
    block_dir = output / 'prior_blocks'
    block_dir.mkdir()
    jobs = [(str(data), str(output), lo, min(lo+10000, len(peaks))) for lo in range(0, len(peaks), 10000)]
    print('Constructing MAESTRO Enhanced prior in %d blocks ...' % len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=prior_workers) as pool:
        paths = list(pool.map(prior_block, jobs))
    prior = sp.hstack([sp.load_npz(p) for p in paths], format='csr')
    if prior.shape != (18631, 169061) or prior.nnz != 374705:
        raise ValueError('MAESTRO prior differs from the recorded experiment.')
    with threadpool_limits(limits=2):
        mmwrite(output / 'Gene_Peak.mtx', prior, field='real', precision=17, symmetry='general')
    # Verify row/column identities and actual count/prior values against the bundle.
    for name in ['Cell_names.tsv', 'Gene_names.tsv', 'Peak_names.tsv']:
        if (output / name).read_text() != (data / 'scMOGS_input' / name).read_text():
            raise ValueError('Rebuilt identifier order differs: ' + name)
    with threadpool_limits(limits=2):
        for name, x in [('Gene_Cell', rna), ('Peak_Cell', atac), ('Gene_Peak', prior)]:
            reference = mmread(data / 'scMOGS_input' / (name + '.mtx.gz')).tocsr()
            if (x != reference).nnz:
                raise ValueError('Rebuilt matrix differs: ' + name)
    files = ['Gene_Cell.mtx', 'Peak_Cell.mtx', 'Gene_Peak.mtx',
             'Gene_names.tsv', 'Peak_names.tsv', 'Cell_names.tsv', 'Cell_metadata.tsv.gz']
    dump(output / 'INPUT_COMPLETE.json', dict(success=True, mode='rebuilt_from_GEO',
         n_cells=40719, n_genes=18631, n_peaks=169061, raw_cell_order_verified=True,
         matrices_exactly_equal_to_bundled_inputs=True,
         output_sha256={name: digest(output / name) for name in files}))
    print('Raw-data QC and gene-peak prior completed and verified.', flush=True)


def prior_block(job):
    """Call the unmodified upstream Enhanced kernel with its full reference."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    data, output, lo, hi = job
    data, output = Path(data), Path(output)
    spec = importlib.util.spec_from_file_location('maestro_enhanced', data / 'MAESTRO/inst/ATACCalculateGenescore.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    genes = pd.Index((output / 'Gene_names.tsv').read_text().splitlines())
    peaks = (output / 'Peak_names.tsv').read_text().splitlines()[lo:hi]
    bed = pd.read_csv(data / 'MAESTRO/data/GRCh38.refgenes.genescore.adjusted.tsv', sep='\t', keep_default_na=False)
    weights, symbols = module.calculate_RP_score(sp.eye(hi-lo, format='csc', dtype=np.float64),
        [re.sub(r'\W', '_', p) for p in peaks], bed, None, 10000, 'Enhanced')
    rows = pd.Index(symbols).get_indexer(genes)
    if (rows < 0).any():
        raise ValueError('Some model genes are absent from the MAESTRO reference.')
    weights = weights.tocsr()[rows].astype(np.float32)
    weights.eliminate_zeros(); weights.sort_indices()
    path = output / ('prior_blocks/%06d_%06d.npz' % (lo, hi))
    sp.save_npz(path, weights)
    print('MAESTRO peaks %d/%d' % (hi, len((output / 'Peak_names.tsv').read_text().splitlines())), flush=True)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--from_raw', action='store_true')
    parser.add_argument('--raw_dir', type=Path)
    parser.add_argument('--prior_workers', type=int, default=3)
    args = parser.parse_args()
    if args.prior_workers < 1:
        parser.error('prior_workers must be positive')
    source, destination = args.data_dir.resolve(), args.output_dir.resolve()
    if (source == destination or source in destination.parents or destination in source.parents):
        parser.error('Keep output_dir separate from the bundled data directory and its ancestors/children.')
    if args.from_raw:
        raw = args.raw_dir or args.output_dir.parent / 'raw'
        download_raw(args.data_dir, raw)
        rebuild_raw(args.data_dir, raw, args.output_dir, args.prior_workers)
    else:
        extract_bundled(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()

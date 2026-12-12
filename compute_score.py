"""Calculate cell–gene scores and export the gsMap marker-score file."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import scipy.sparse as sp
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from scMOGS.tools import read_names, digest, dump_json


def zrows(x):
    x = x - x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    return x / np.where(sd > 0, sd, 1)


def score_rows(cell_embedding, gene_embedding, peak_embedding, prior, rows):
    """Equal-weight RNA and prior-linked ATAC scores, standardized across cells."""
    rna = zrows(gene_embedding[rows] @ cell_embedding.T)
    # Associativity avoids materializing a peaks-by-cells matrix.
    atac = zrows((prior[rows] @ peak_embedding) @ cell_embedding.T)
    return 0.5 * rna + 0.5 * atac


def compute_CGS(data_dir, result_dir, save_dir, species='human', homologs_path=None,
                sample_name=None, gene_chunk=256):
    source, result, workdir = [Path(p).resolve() for p in [data_dir, result_dir, save_dir]]
    sample_name = sample_name or result.name
    if not sample_name or sample_name in ('.', '..') or '/' in sample_name or '\\' in sample_name:
        raise ValueError('sample_name must be a single directory name')
    if species not in ('human', 'mouse') or gene_chunk < 1:
        raise ValueError('species must be human or mouse, and gene_chunk must be positive')
    names = {key: read_names(source/(key+'_names.tsv')) for key in ['Cell', 'Gene', 'Peak']}
    for key, identifiers in names.items():
        if not identifiers.equals(read_names(result/(key+'_names.tsv'))):
            raise ValueError(key+' identifier order differs from the training input')
    config = json.loads((result/'training_config.json').read_text())
    # Use the exact prior representation fingerprinted during training.
    prior_name = 'Gene_Peak.mtx' if 'Gene_Peak.mtx' in config['input_sha256'] else 'Gene_Peak.mtx.gz'
    for name in [prior_name, 'Gene_names.tsv', 'Peak_names.tsv', 'Cell_names.tsv']:
        if digest(source/name) != config['input_sha256'][name]:
            raise ValueError(name+' has changed since training')
    prior = sp.csr_matrix(mmread(source/prior_name), dtype=np.float32)
    prior.sum_duplicates()
    prior.eliminate_zeros()
    if prior.shape != (len(names['Gene']), len(names['Peak'])):
        raise ValueError('Gene–peak prior dimensions do not match identifiers')
    embeddings = [np.load(result/(kind+'_embedding.npy'), mmap_mode='r')
                  for kind in ['cell', 'gene', 'peak']]
    for x, key in zip(embeddings, ['Cell', 'Gene', 'Peak']):
        if x.ndim != 2 or x.shape[0] != len(names[key]) or not np.isfinite(x).all():
            raise ValueError('Invalid '+key+' embedding')
    if len({x.shape[1] for x in embeddings}) != 1:
        raise ValueError('Embedding dimensions differ')
    counts = np.load(result/'gene_sampling_counts.npy')
    if counts.shape != (len(names['Gene']),):
        raise ValueError('Gene sampling count dimensions differ')
    used = np.flatnonzero(counts > 0)
    symbols = names['Gene'][used].to_numpy()
    if species == 'mouse':
        path = Path(homologs_path) if homologs_path else Path(__file__).parent/'scMOGS/mouse_human_homologs.txt'
        homologs = pd.read_csv(path, sep='\t', dtype=str)
        mapping = dict(zip(homologs['MOUSE_GENE_SYM'], homologs['HUMAN_GENE_SYM']))
        mapped = pd.Index(symbols).map(mapping)
        keep = ~pd.isna(mapped) & (mapped != '')
        used, symbols = used[keep], mapped[keep].to_numpy()
        if pd.Index(symbols).has_duplicates:
            raise ValueError('Multiple scored mouse genes map to the same human symbol; '
                             'supply an unambiguous homologs_path mapping')
    if not len(used):
        raise ValueError('No sampled genes remain after gene mapping')
    if 'HUMAN_GENE_SYM' in names['Cell']:
        raise ValueError('A cell identifier conflicts with the HUMAN_GENE_SYM output column')
    directory = workdir/sample_name/'latent_to_gene'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory/(sample_name+'_gene_marker_score.feather')
    temporary = target.with_suffix('.feather.partial')
    schema = pa.schema([pa.field('HUMAN_GENE_SYM', pa.string())] +
                       [pa.field(str(name), pa.float32()) for name in names['Cell']])
    print('Computing CGS for %d genes and %d cells...' % (len(used), len(names['Cell'])), flush=True)
    try:
        # Feather V2 uses the Arrow IPC file format. Write row batches to limit RAM.
        with pa.OSFile(str(temporary), 'wb') as sink:
            options = ipc.IpcWriteOptions(compression='lz4')
            with ipc.new_file(sink, schema, options=options) as writer:
                for lo in range(0, len(used), gene_chunk):
                    hi = min(lo+gene_chunk, len(used))
                    values = score_rows(*embeddings, prior, used[lo:hi]).astype(np.float32)
                    if not np.isfinite(values).all():
                        raise FloatingPointError('Nonfinite cell–gene scores')
                    arrays = [pa.array(symbols[lo:hi], type=pa.string())]
                    arrays += [pa.array(values[:, j], type=pa.float32()) for j in range(values.shape[1])]
                    writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    dump_json(directory/'score_summary.json', dict(sample_name=sample_name, species=species,
              n_genes=len(used), n_cells=len(names['Cell']), RNA_weight=0.5, ATAC_weight=0.5,
              input_order_preserved=True, marker_score_file=target.name))
    print('CGS saved to', target, flush=True)
    return target


def main():
    p = argparse.ArgumentParser(description='Computing the cell–gene interaction score')
    p.add_argument('--input_file', required=True, help='Input dataset directory')
    p.add_argument('--embedding_file', required=True, help='Directory containing trained embeddings')
    p.add_argument('--output_file', required=True, help='gsMap work directory')
    p.add_argument('--species', choices=['human', 'mouse'], default='human')
    p.add_argument('--homologs_path', default=str(Path(__file__).parent/'scMOGS/mouse_human_homologs.txt'))
    p.add_argument('--sample_name', help='Sample name; defaults to the embedding directory name')
    p.add_argument('--gene_chunk', type=int, default=256, help='Genes per scoring block')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if args.threads < 1 or args.gene_chunk < 1:
        p.error('threads and gene_chunk must be positive')
    with threadpool_limits(limits=args.threads):
        compute_CGS(args.input_file, args.embedding_file, args.output_file, args.species,
                    args.homologs_path, args.sample_name, args.gene_chunk)


if __name__ == '__main__':
    main()

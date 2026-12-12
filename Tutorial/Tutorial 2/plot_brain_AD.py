"""Plot brain AD cell associations in the established scMOGS UMAP style."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('NUMBA_NUM_THREADS', '2')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

PARAMETERS = dict(n_neighbors=15, metric='euclidean', use_rep='X',
    neighbors_random_state=0, leiden_resolution=0.5, leiden_random_state=0,
    leiden_flavor='leidenalg', umap_random_state=0, umap_min_dist=0.5,
    umap_spread=1.0, umap_init_pos='spectral')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def read_coordinates(path, cells):
    frame = pd.read_csv(path, sep='\t', dtype={'cell': str, 'cluster': str}, keep_default_na=False)
    if not frame.cell.is_unique or set(frame.cell) != set(cells):
        raise ValueError('UMAP coordinates and input cell IDs differ.')
    frame = frame.set_index('cell').loc[cells].rename_axis('cell').reset_index()
    if not np.isfinite(frame[['UMAP1', 'UMAP2']]).all().all():
        raise ValueError('Nonfinite UMAP coordinates.')
    return frame


def calculate_coordinates(embedding_dir, input_dir, output_dir):
    import scanpy as sc
    from threadpoolctl import threadpool_limits
    cells = pd.Index((input_dir / 'Cell_names.tsv').read_text().splitlines())
    if not cells.is_unique:
        raise ValueError('Duplicate input cell IDs.')
    path = embedding_dir / 'cell_embedding.npy'
    embedding = np.load(path)
    if embedding.shape != (len(cells), 64) or not np.isfinite(embedding).all():
        raise ValueError('Expected a finite cell-by-64 scMOGS embedding.')
    exported_cells = embedding_dir / 'Cell_names.tsv'
    if exported_cells.exists() and exported_cells.read_text().splitlines() != cells.tolist():
        raise ValueError('Embedding and model-input cell order differ.')
    identity = dict(embedding_sha256=sha256(path), cells_sha256=sha256(input_dir / 'Cell_names.tsv'),
                    parameters=PARAMETERS, scanpy_version=sc.__version__)
    cache = output_dir / 'umap_coordinates.tsv.gz'
    proof_path = output_dir / 'UMAP_PROVENANCE.json'
    if cache.exists() and proof_path.exists():
        old = json.loads(proof_path.read_text())
        if all(old.get(k) == v for k, v in identity.items()) and old['coordinates_sha256'] == sha256(cache):
            print('Reusing verified UMAP from this embedding.', flush=True)
            return read_coordinates(cache, cells)
        raise ValueError('Cached UMAP belongs to different settings; choose a new plot directory.')
    print('Computing neighbors, Leiden clusters and UMAP from %d embeddings ...' % len(cells), flush=True)
    data = sc.AnnData(embedding)
    data.obs_names = cells
    with threadpool_limits(limits=2):
        sc.pp.neighbors(data, n_neighbors=15, use_rep='X', metric='euclidean', random_state=0)
        kwargs = {'flavor': 'leidenalg'} if 'flavor' in inspect.signature(sc.tl.leiden).parameters else {}
        sc.tl.leiden(data, resolution=0.5, random_state=0, key_added='cluster',
                     directed=True, n_iterations=-1, **kwargs)
        sc.tl.umap(data, random_state=0, min_dist=0.5, spread=1.0, init_pos='spectral')
    frame = pd.DataFrame(dict(cell=cells, cluster=data.obs.cluster.astype(str).to_numpy(),
                             UMAP1=data.obsm['X_umap'][:, 0], UMAP2=data.obsm['X_umap'][:, 1]))
    frame.to_csv(cache, sep='\t', index=False)
    save_json(proof_path, dict(identity, n_cells=len(cells), n_clusters=int(frame.cluster.nunique()),
                              coordinates_sha256=sha256(cache), annotations_or_GWAS_used=False))
    print('UMAP complete: %d clusters.' % frame.cluster.nunique(), flush=True)
    return frame


def merge_associations(coordinates, result_file):
    result = pd.read_csv(result_file, dtype={'spot': str})
    required = {'spot', 'p', 'fdr_adjusted_p', 'significant'}
    if not required <= set(result):
        raise ValueError('Association file lacks columns: ' + repr(sorted(required-set(result))))
    if not result.spot.is_unique or set(result.spot) != set(coordinates.cell):
        raise ValueError('Association and UMAP cell identifiers differ.')
    p = result.p.to_numpy(float)
    q = result.fdr_adjusted_p.to_numpy(float)
    if not (np.isfinite(p).all() and np.isfinite(q).all()
            and ((p >= 0) & (p <= 1)).all() and ((q >= 0) & (q <= 1)).all()):
        raise ValueError('Invalid P or FDR values.')
    order = np.argsort(p, kind='mergesort')
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    np.testing.assert_allclose(q[order], np.minimum(adjusted, 1), rtol=1e-7, atol=1e-14,
                               err_msg='BH FDR must be calculated across all cells.')
    flags = result.significant.astype(str).str.lower()
    if not flags.isin(['true', 'false']).all() or not np.array_equal(flags.eq('true'), q < 0.1):
        raise ValueError('Significance flags disagree with FDR < 0.1.')
    result['significant'] = q < 0.1
    result['neg_log10p'] = -np.log10(np.clip(p, 1e-300, 1))
    return coordinates.merge(result, left_on='cell', right_on='spot', how='left', validate='one_to_one')


def style_axis(ax):
    ax.set_aspect('equal', adjustable='box')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('UMAP1', loc='left', fontsize=12)
    ax.set_ylabel('UMAP2', loc='bottom', fontsize=12)
    for end in [(0.2, 0), (0, 0.2)]:
        ax.annotate('', xy=end, xycoords='axes fraction', xytext=(0, 0),
                    textcoords='axes fraction', arrowprops=dict(arrowstyle='->',
                    color='black', lw=1.5, shrinkA=0, shrinkB=0))


def draw_disease_umap(frame, prefix):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.labelsize': 12, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sig = frame.significant.to_numpy(bool)
    score = frame.neg_log10p.to_numpy(float)
    vmax = max(float(np.percentile(score, 95)), np.finfo(float).eps)
    norm = Normalize(vmin=0, vmax=vmax)
    xy = frame[['UMAP1', 'UMAP2']].to_numpy()
    ax.scatter(xy[~sig, 0], xy[~sig, 1], color='lightgray', s=5.0,
               linewidths=0, rasterized=True)
    selected = np.flatnonzero(sig)
    selected = selected[np.argsort(score[selected], kind='stable')]
    ax.scatter(xy[selected, 0], xy[selected, 1], c=score[selected], cmap='Reds',
               norm=norm, s=5.0, linewidths=0, rasterized=True)
    style_axis(ax)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap='Reds'), ax=ax, fraction=0.045, pad=0.035)
    cb.set_label(''); cb.ax.set_title('CDAS', fontsize=10, pad=8)
    cb.ax.tick_params(labelsize=9)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(str(prefix) + '.' + ext, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return dict(n_cells=len(frame), n_significant=int(sig.sum()),
        significant_percent=float(100*sig.mean()), significance='BH FDR < 0.1 across all cells',
        CDAS='-log10(P)', vmin=0, vmax=vmax,
        color_scale='Reds; vmax=95th percentile across all cells; values above vmax clipped',
        nonsignificant_color='lightgray', scatter_point_area_pt2=5.0,
        figure_inches=[4.5, 4], dpi=300, title=None)


def export_summaries(frame, input_dir, output_dir):
    rows = frame.groupby('cluster', sort=False).agg(n_cells=('cell', 'size'),
        n_significant=('significant', 'sum'), mean_z=('z', 'mean'))
    rows['significant_percent'] = 100*rows.n_significant/rows.n_cells
    rows.to_csv(output_dir / 'AD_cluster_summary.csv')
    meta = input_dir / 'Cell_metadata.tsv.gz'
    if meta.exists():
        obs = pd.read_csv(meta, sep='\t', dtype=str, keep_default_na=False)
        if not obs.cell_id.is_unique or set(obs.cell_id) != set(frame.cell):
            raise ValueError('Cell metadata and UMAP cell identifiers differ.')
        joined = frame.merge(obs[['cell_id', 'donor']],
                             left_on='cell', right_on='cell_id', validate='one_to_one')
        table = joined.groupby('donor').agg(n_cells=('cell', 'size'),
            n_significant=('significant', 'sum'), mean_z=('z', 'mean'))
        table['significant_percent'] = 100*table.n_significant/table.n_cells
        table.to_csv(output_dir / 'AD_donor_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--embedding_dir', type=Path)
    parser.add_argument('--result_file', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--sample_name', default='brain_GSE207334')
    parser.add_argument('--trait_name', default='AD_GCST90027158_buildGRCh38')
    parser.add_argument('--reference_coordinates', type=Path,
        help='Optional existing coordinates for an explicitly separate reference-only plot.')
    args = parser.parse_args()
    if not args.embedding_dir and not args.reference_coordinates:
        parser.error('Provide --embedding_dir to plot a newly trained model.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.reference_coordinates:
        cells = pd.Index((args.input_dir / 'Cell_names.tsv').read_text().splitlines())
        coordinates = read_coordinates(args.reference_coordinates, cells)
    else:
        coordinates = calculate_coordinates(args.embedding_dir, args.input_dir, args.output_dir)
    frame = merge_associations(coordinates, args.result_file)
    prefix = args.output_dir / (args.sample_name + '_' + args.trait_name + '_fdr')
    info = draw_disease_umap(frame, prefix)
    info.update(result_sha256=sha256(args.result_file),
                reference_plot_only=args.reference_coordinates is not None)
    save_json(str(prefix) + '_plot_metadata.json', info)
    export_summaries(frame, args.input_dir, args.output_dir)
    print(json.dumps(info, indent=2), flush=True)
    print('Saved AD UMAP (PNG/PDF) and descriptive summaries.', flush=True)


if __name__ == '__main__':
    main()

"""Train scMOGS on paired RNA/ATAC count matrices and a gene–peak prior."""
import argparse
from pathlib import Path


def retention_fraction(value):
    fraction = float(value)
    if not 0 < fraction <= 1:
        raise argparse.ArgumentTypeError('edge_retention must lie in (0, 1], e.g. 0.75 for 75%')
    return fraction


def parser():
    p = argparse.ArgumentParser(description='Training HGNN on the heterogeneous graph')
    p.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    p.add_argument('--labsm', type=float, default=0.1, help='Label smoothing rate')
    p.add_argument('--wd', type=float, default=0.1, help='Weight decay')
    p.add_argument('--nlayers', type=int, default=3, help='Number of graph convolution layers')
    p.add_argument('--n_hid', type=int, default=104, help='HGNN hidden dimensionality')
    p.add_argument('--nheads', type=int, default=8, help='Number of attention heads')
    p.add_argument('--neighbor', type=int, default=20, help='Molecular neighbors sampled per cell and modality')
    p.add_argument('--cell_size', type=int, default=50, help='Cells per subgraph')
    p.add_argument('--edge_retention', type=retention_fraction, default=0.75,
                   help='Fraction of positive RNA/ATAC edges retained per cell by count, in (0, 1] (default: 0.75)')
    p.add_argument('--epochs_p1', type=int, default=100, help='Epochs in the first training stage')
    p.add_argument('--epochs_p2', type=int, default=50, help='Epochs in the second training stage')
    p.add_argument('--device', default='0', help='CUDA device ID, e.g. 0, or cpu')
    p.add_argument('--input_file', required=True, help='Directory containing the six input files')
    p.add_argument('--output_file', required=True, help='Directory for embeddings and checkpoint')
    p.add_argument('--seed', type=int, default=20261030, help='Training and subgraph sampling seed')
    p.add_argument('--cluster_seed', type=int, default=0, help='RNA initialization seed')
    p.add_argument('--threads', type=int, default=2, help='CPU threads')
    return p


def main():
    p = parser()
    args = p.parse_args()
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from scMOGS.data import EDGE_SEED, FEATURE_CONFIG, prepare_data
    from scMOGS.model import MultimodalFeatureEncoder, OmicTrainerPred
    from scMOGS.tools import load_inputs, init_cluster, subgraph_extract, set_seed, digest, dump_json, matrix_path
    if args.epochs_p1 < 1 or args.epochs_p2 < 1:
        p.error('Both training stages require at least one epoch')
    if args.threads < 1 or args.cell_size < 1 or args.neighbor < 1:
        p.error('threads, cell_size and neighbor must be positive')
    if args.nheads < 1 or args.n_hid < 1 or args.n_hid % args.nheads or args.nlayers < 1:
        p.error('n_hid must be positive and divisible by nheads; nlayers must be positive')
    if not 0 <= args.labsm < 1 or args.lr <= 0 or args.wd < 0:
        p.error('Require 0 <= labsm < 1, lr > 0 and wd >= 0')
    source, dest = Path(args.input_file).resolve(), Path(args.output_file).resolve()
    if dest == source:
        p.error('input_file and output_file must be different directories')
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'checkpoint.pt').exists() or (dest/'training_config.json').exists():
        p.error('The output directory already contains a run; choose a new output_file')
    if args.device.lower() == 'cpu':
        device = torch.device('cpu')
    else:
        value = args.device if args.device.startswith('cuda:') else 'cuda:'+args.device
        try:
            device = torch.device(value)
            if not torch.cuda.is_available():
                p.error('CUDA is unavailable; use --device cpu')
            torch.cuda.set_device(device)
        except (ValueError, RuntimeError) as exc:
            p.error(str(exc))
    torch.set_num_threads(args.threads)
    print('Using', device, flush=True)
    with threadpool_limits(limits=args.threads):
        rna, atac, prior, names = load_inputs(source)
        labels = init_cluster(rna, seed=args.cluster_seed)
        if labels.max() >= args.n_hid:
            p.error('n_hid must exceed the largest RNA pseudo-label; increase --n_hid')
        indices, node_ids, counts = subgraph_extract(rna, atac, neighbor=[args.neighbor],
                                                    cell_size=args.cell_size, seed=args.seed)
        print('Cells: %d; genes: %d; peaks: %d; subgraphs: %d' %
              (rna.shape[1], rna.shape[0], atac.shape[0], len(indices)), flush=True)
        data = prepare_data(rna, atac, prior, indices, labels, counts, dest/'preprocessing',
                            edge_retention=args.edge_retention)
        graph_stats = data['graph_stats']
        print('Message-passing edge retention: %.0f%%; RNA: %d/%d; ATAC: %d/%d' %
              (100*args.edge_retention, graph_stats['rna_retained_nnz'], graph_stats['rna_original_nnz'],
               graph_stats['atac_retained_nnz'], graph_stats['atac_original_nnz']), flush=True)
        np.save(dest/'indices.npy', np.asarray(indices, dtype=object), allow_pickle=True)
        np.save(dest/'Node_Ids.npy', node_ids)
        np.save(dest/'initial_rna_leiden.npy', labels)
        for key, values in names.items():
            (dest/(key+'_names.tsv')).write_text('\n'.join(values)+'\n')
        input_files = [matrix_path(source, name).name for name in
                       ['Gene_Cell.mtx', 'Peak_Cell.mtx', 'Gene_Peak.mtx']]
        input_files += ['Gene_names.tsv', 'Peak_names.tsv', 'Cell_names.tsv']
        config = dict(vars(args), **FEATURE_CONFIG, projection_dim=64, dropout=0.3,
                      context_bottleneck=32, context_seed=20261103,
                      edge_seed=EDGE_SEED,
                      relations=4, rna_score_weight=0.5,
                      input_sha256={name: digest(source/name) for name in input_files})
        dump_json(dest/'training_config.json', config)
        # Feature preparation and RNA initialization do not advance the training RNG.
        set_seed(args.seed)
        model = MultimodalFeatureEncoder([x.shape[1] for x in data['features']],
                    hidden_dim=args.n_hid, num_heads=args.nheads, num_layers=args.nlayers).to(device)
        trainer = model.train_model(data, device=device, lr_rate=args.lr, weight_decay=args.wd,
                    label_smooth_rate=args.labsm, epochs_p1=args.epochs_p1,
                    epochs_p2=args.epochs_p2, save_path=dest)
        torch.save(dict(model=model.state_dict(), decoder=trainer.interaction_decoder.state_dict(),
                        input_dims=[x.shape[1] for x in data['features']], config=config), dest/'checkpoint.pt')
        result = OmicTrainerPred(data, model, device=device)
        np.save(dest/'pred.npy', result['pred_label'])
        for kind, count in zip(['cell', 'gene', 'peak'], counts):
            np.save(dest/(kind+'_embedding.npy'), result[kind+'_embedding'])
            np.save(dest/(kind+'_sampling_counts.npy'), count)
        dump_json(dest/'training_summary.json', dict(n_cells=rna.shape[1], n_genes=rna.shape[0],
                    n_peaks=atac.shape[0], n_subgraphs=len(indices), n_initial_clusters=len(np.unique(labels)),
                    n_genes_sampled=int((counts[1]>0).sum()), n_peaks_sampled=int((counts[2]>0).sum()),
                    embedding_dim=64, phase_epochs=[args.epochs_p1, args.epochs_p2],
                    input_order_preserved=True, graph_stats=graph_stats))
    print('Embeddings saved to', dest, flush=True)


if __name__ == '__main__':
    main()

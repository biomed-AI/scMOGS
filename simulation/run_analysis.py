"""Train scMOGS, fit matched simulation S-LDSC and evaluate held-out truth."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))


def association(c):
    import shutil
    import numpy as np
    import pandas as pd
    from scmogs_sim.gsmap_adapter import prepare_quick_resource
    from scmogs_sim.io import digest, dump

    score = c.output_dir/'scores/simulation/latent_to_gene/simulation_gene_marker_score.feather'
    gwas = c.case_dir/'gwas/simulated_gwas.tsv.gz'
    dest = c.output_dir/'associations'
    dest.mkdir(parents=True, exist_ok=True)
    result_path = dest/'scMOGS_simulation_fdr.csv.gz'
    if result_path.exists():
        raise FileExistsError('Choose a new output_dir: '+str(result_path))
    # Check simulated GWAS coordinates against its own empirical LD reference.
    meta = pd.read_parquet(c.ld_reference/'regression_snps.parquet').set_index('SNP')
    g = pd.read_csv(gwas, sep='\t', dtype={'SNP': str}).set_index('SNP')
    if not g.index.is_unique or not meta.index.is_unique:
        raise ValueError('Duplicate SNPs in simulated GWAS/reference')
    common = meta.index.intersection(g.index)
    if not len(common):
        raise ValueError('No matching simulation GWAS/reference SNPs')
    for field in ['CHR', 'BP']:
        np.testing.assert_array_equal(g.loc[common, field], meta.loc[common, field],
                                      err_msg='GWAS/reference coordinate mismatch')
    resource = prepare_quick_resource(c.ld_reference, c.output_dir/'gsmap_quick_resource')
    command = [sys.executable, str(PACKAGE/'spatial_ldsc.py'),
        '--workdir', str(c.output_dir/'scores'), '--sample_name', 'simulation',
        '--trait_name', 'simulated_GWAS', '--sumstats_file', str(gwas),
        '--resource_dir', str(resource), '--threads', str(c.threads),
        '--cell_chunk', str(c.cell_chunk), '--n_blocks', str(c.jackknife_blocks)]
    if c.gsmap_python:
        command.extend(['--gsmap_python', c.gsmap_python])
    subprocess.run(command, check=True)
    official_dir = c.output_dir/'scores/simulation/spatial_ldsc'
    prefix = 'simulation_simulated_GWAS'
    shutil.copy2(official_dir/(prefix+'_fdr.csv.gz'), result_path)
    shutil.copy2(official_dir/(prefix+'_gsMap_quick_validation.json'), dest/'gsMap_quick_validation.json')
    summary = json.loads((official_dir/(prefix+'_summary.json')).read_text())
    summary.update(truth_used=False, null_calibration=False,
        CGS_sha256=digest(score), GWAS_sha256=digest(gwas),
        LD_reference='Matched simulation empirical LD; adapted to gsMap quick file layout')
    dump(dest/'summary.json', summary)


def evaluate(c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
    from scmogs_sim.io import dump
    truth = pd.read_parquet(c.case_dir/'truth/cell_truth.parquet')
    result = pd.read_csv(c.output_dir/'associations/scMOGS_simulation_fdr.csv.gz').rename(columns={'spot': 'cell_id'})
    if not truth.cell_id.is_unique or not result.cell_id.is_unique or set(truth.cell_id) != set(result.cell_id):
        raise ValueError('Evaluation requires exactly all truth cells, one result per cell')
    frame = truth.merge(result, on='cell_id', validate='one_to_one')
    if not pd.api.types.is_bool_dtype(frame.susceptible): raise ValueError('susceptible truth must be boolean')
    y, score = frame.susceptible.to_numpy(), frame.z.to_numpy()
    if not np.isfinite(score).all(): raise ValueError('Nonfinite evaluation scores')
    dest = c.output_dir/'evaluation'; dest.mkdir(exist_ok=True)
    positive, negative = int(y.sum()), int((~y).sum())
    metrics = dict(n_cells=len(y), n_positive=positive, n_negative=negative)
    if positive and negative:
        metrics.update(AUROC=roc_auc_score(y, score), AUPRC=average_precision_score(y, score))
        fpr, tpr, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axes[0].plot(fpr, tpr, label='scMOGS (AUROC %.3f)' % metrics['AUROC'])
        axes[0].plot([0, 1], [0, 1], '--', color='grey')
        axes[0].set(xlabel='False positive rate', ylabel='True positive rate')
        axes[1].plot(recall, precision, label='scMOGS (AUPRC %.3f)' % metrics['AUPRC'])
        axes[1].axhline(y.mean(), linestyle='--', color='grey')
        axes[1].set(xlabel='Recall', ylabel='Precision')
        for ax in axes: ax.legend(frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        fig.savefig(dest/'ROC_PR.png', dpi=300); fig.savefig(dest/'ROC_PR.pdf'); plt.close(fig)
    for label, selected in [('P_lt_0.05', frame.p.to_numpy() < 0.05), ('BH_q_lt_0.1', frame.fdr_adjusted_p.to_numpy() < 0.1)]:
        tp, fp = int((selected & y).sum()), int((selected & ~y).sum())
        metrics[label+'_TPR'] = tp/positive if positive else None
        metrics[label+'_FPR'] = fp/negative if negative else None
        metrics[label+'_FDP'] = fp/max(tp+fp, 1)
    pd.DataFrame([metrics]).to_csv(dest/'cell_metrics.csv', index=False)
    types = frame.groupby('source_state', as_index=False).agg(mean_z=('z', 'mean'),
        n_cells=('z', 'size'), n_positive=('susceptible', 'sum'))
    types = types.sort_values(['mean_z', 'source_state'], ascending=[False, True])
    n_positive_types = int((types.n_positive > 0).sum())
    if n_positive_types:
        metrics['raw_mean_z_type_Recall_at3'] = int((types.head(3).n_positive > 0).sum())/n_positive_types
    types.to_csv(dest/'type_ranking_raw_mean_Z.csv', index=False)
    dump(dest/'metrics.json', dict(**metrics, AUPRC_definition='sklearn average_precision_score',
        type_ranking='Exploratory raw mean Z; no type-level null calibration',
        empirical_FDP_is_not_a_guaranteed_FDR_bound=True, truth_accessed_only_for_evaluation=True))
    if c.summary_only:
        summary_keys = ('n_cells', 'n_positive', 'n_negative', 'AUROC', 'AUPRC')
        metrics = {key: metrics[key] for key in summary_keys if key in metrics}
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case_dir', required=True, type=Path, help='Generated outputs/joint_repXX')
    p.add_argument('--output_dir', required=True, type=Path)
    p.add_argument('--ld_reference', type=Path, help='Matched shared/local_ld; required for ldsc/all')
    p.add_argument('--stage', choices=['train', 'score', 'ldsc', 'evaluate', 'all'], default='all')
    p.add_argument('--summary-only', action='store_true',
                   help='Print only cell counts, AUROC and AUPRC during evaluation')
    p.add_argument('--epochs_p1', type=int, default=100)
    p.add_argument('--epochs_p2', type=int, default=50)
    p.add_argument('--edge_retention', type=float, default=0.75)
    p.add_argument('--device', default='0')
    p.add_argument('--seed', type=int, default=20261030)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--cell_chunk', type=int, default=32)
    p.add_argument('--jackknife_blocks', type=int, default=200)
    p.add_argument('--gsmap_python', help='Python with gsMap 1.73.5; alternatively set GSMAP_PYTHON')
    c = p.parse_args()
    if min(c.threads, c.cell_chunk, c.jackknife_blocks, c.epochs_p1, c.epochs_p2) < 1 or c.jackknife_blocks < 2:
        p.error('Threads/chunks/epochs must be positive and jackknife_blocks >= 2')
    if not 0 < c.edge_retention <= 1: p.error('edge_retention must lie in (0,1]')
    if c.stage in ['all', 'ldsc'] and not c.ld_reference: p.error('--ld_reference is required')
    c.case_dir, c.output_dir = c.case_dir.resolve(), c.output_dir.resolve()
    if c.ld_reference: c.ld_reference = c.ld_reference.resolve()
    if c.output_dir == c.case_dir or c.case_dir in c.output_dir.parents:
        p.error('Keep analysis output separate from generated case inputs')
    c.output_dir.mkdir(parents=True, exist_ok=True)
    from scmogs_sim.io import dump, lock
    with lock(c.output_dir/'.analysis.lock'):
        manifest = dict(case_dir=str(c.case_dir), ld_reference=str(c.ld_reference) if c.ld_reference else None,
                        epochs=[c.epochs_p1, c.epochs_p2], edge_retention=c.edge_retention,
                        seed=c.seed, jackknife_blocks=c.jackknife_blocks,
                        association_backend='gsMap quick_mode 1.73.5')
        saved = c.output_dir/'analysis_config.json'
        if saved.exists():
            old = json.loads(saved.read_text())
            for key in manifest:
                if key == 'ld_reference' and manifest[key] is None: continue
                if old.get(key) != manifest[key]: raise ValueError('Analysis settings changed; choose a new output_dir')
        else: dump(saved, manifest)
        if c.stage in ['all', 'train']:
            subprocess.run([sys.executable, str(PACKAGE/'train_model.py'), '--input_file', str(c.case_dir/'model_input'),
                '--output_file', str(c.output_dir/'embeddings'), '--epochs_p1', str(c.epochs_p1),
                '--epochs_p2', str(c.epochs_p2), '--edge_retention', str(c.edge_retention),
                '--seed', str(c.seed), '--device', c.device, '--threads', str(c.threads)], check=True)
        if c.stage in ['all', 'score']:
            subprocess.run([sys.executable, str(PACKAGE/'compute_score.py'), '--input_file', str(c.case_dir/'model_input'),
                '--embedding_file', str(c.output_dir/'embeddings'), '--output_file', str(c.output_dir/'scores'),
                '--species', 'human', '--sample_name', 'simulation', '--threads', str(c.threads)], check=True)
        if c.stage in ['all', 'ldsc']: association(c)
        if c.stage in ['all', 'evaluate']: evaluate(c)


if __name__ == '__main__':
    main()

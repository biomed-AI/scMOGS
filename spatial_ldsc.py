"""Run official gsMap quick-mode S-LDSC and add cell-wise BH correction."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir', required=True, help='CGS output work directory')
    p.add_argument('--sample_name', required=True)
    p.add_argument('--trait_name', required=True)
    p.add_argument('--sumstats_file', required=True, help='GWAS summary statistics with SNP, Z and N')
    p.add_argument('--resource_dir', required=True, help='gsMap quick_mode and LDSC_resource directory')
    p.add_argument('--gsmap_python', default=os.environ.get('GSMAP_PYTHON', sys.executable),
                   help='Python with gsMap 1.73.5 installed; defaults to GSMAP_PYTHON or this interpreter')
    p.add_argument('--cell_chunk', type=int, default=32, help='Cells per quick-mode LD-score chunk')
    p.add_argument('--threads', type=int, default=2, help='CPU regression workers')
    p.add_argument('--n_blocks', type=int, default=200, help='Equal SNP-count jackknife blocks')
    p.add_argument('--chisq_max', type=int, default=200, help='Retain GWAS SNPs with Z squared below this value')
    p.add_argument('--device', default=None, help='Compatibility option; gsMap quick regression uses CPU')
    p.add_argument('--_gsmap_worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.cell_chunk, args.threads, args.chisq_max) < 1 or args.n_blocks < 2:
        p.error('cell_chunk, threads and chisq_max must be positive; n_blocks must be >= 2')
    for label in [args.sample_name, args.trait_name]:
        if not label or label in ('.', '..') or '/' in label or '\\' in label:
            p.error('sample_name and trait_name must be single directory names')
    # Limit BLAS before importing NumPy; cell-level workers provide parallelism.
    for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    executable = shutil.which(args.gsmap_python)
    if executable is None:
        p.error('Cannot find --gsmap_python. Install gsMap 1.73.5 in Python >= 3.10.')
    # Different virtual environments may symlink the same Python binary.
    # Compare invocation paths, preserving their environment-specific prefixes.
    if not args._gsmap_worker and os.path.abspath(executable) != os.path.abspath(sys.executable):
        command = [executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:], '--_gsmap_worker']
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode)
        return
    from scMOGS.ldsc import run_gsmap_quick
    try:
        run_gsmap_quick(args)
    except ImportError as error:
        raise SystemExit(
            'The selected Python cannot import gsMap and its dependencies. Install gsMap==1.73.5 '
            'in Python >= 3.10 and supply --gsmap_python or GSMAP_PYTHON. Details: ' + str(error)
        ) from error


if __name__ == '__main__':
    main()

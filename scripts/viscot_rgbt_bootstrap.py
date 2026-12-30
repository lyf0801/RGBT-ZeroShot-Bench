"""Read-only relocation of the same VisCoT single-modal dependency paths."""
import os
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[1]
base = root.parents[1] / 'miniconda3/envs/pytorch2.3.1'
paths = [root, root / 'scripts', root / 'vendor/Visual-CoT',
         root / '.venvs/visionllmv2/lib/python3.10/site-packages',
         base / 'lib/python3.10/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = list(map(str, paths))
if sys.argv[1:2] == ['--launch']:
    import torch
    workers = int(os.environ.get('VISCOT_RGBT_GPUS', '8'))
    if torch.cuda.device_count() < workers:
        raise RuntimeError(f'Requested {workers} GPUs, visible {torch.cuda.device_count()}')
    from torch.distributed.run import main
    main(['--standalone', '--nnodes=1', f'--nproc_per_node={workers}',
          '--log_dir', str(Path(sys.argv[2]) / 'ddp_logs'), '--tee', '3',
          '--no-python', sys.executable, '-u', '-S', str(Path(__file__).resolve()),
          *sys.argv[2:]])
else:
    entry = root / 'scripts/evaluate_viscot_rgbt_zenith.py'
    data = root.parent / 'dataset_and_pretrain_model/datasets/VG'
    sys.argv = [str(entry), '--output', sys.argv[1], '--data-root', str(data/'image_data'),
                '--split-root', str(data/'ref_data_shuffled'), '--resume',
                '--expected-world-size', os.environ.get('VISCOT_RGBT_GPUS', '8'), *sys.argv[2:]]
    runpy.run_path(str(entry), run_name='__main__')

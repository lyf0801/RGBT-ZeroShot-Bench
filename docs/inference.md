# Inference guide

To check saved predictions on CPU, go to [Evaluation](#evaluation). To run inference, choose a method from the [model index](../MODEL_ZOO.md) and use its [recorded package versions](../configs/environments/versions.csv).

## Installation

Run the following commands from the repository root with Python 3.10 or newer. Each model runs in its own environment.

```bash
python -m pip install -r requirements.txt
python run.py --check
python run.py --list
```

## Dataset setup

Download the [dataset archives](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/tree/main). Set `DATASET_ROOT` to the folder where you want to extract the dataset. If the files are already extracted, set it to their common parent and skip the extraction steps.

```bash
export DATASET_ROOT="/path/to/RGBT-Ground-Dataset"
```

Extract the three annotation archives directly into `$DATASET_ROOT`. They create `rgbtvg_flir/`, `rgbtvg_m3fd/` and `rgbtvg_mfad/`. Only these annotations are needed to score predictions.

```bash
DOWNLOAD_DIR="/path/to/downloads"
mkdir -p "$DATASET_ROOT"
for dataset in flir m3fd mfad; do
  tar -xf "$DOWNLOAD_DIR/ann_${dataset}.tar" -C "$DATASET_ROOT"
done
```

For inference or the full test viewer, extract the image archives into the same directory. They create `$DATASET_ROOT/image_data/`.

```bash
for dataset in flir m3fd mfad; do
  tar -xf "$DOWNLOAD_DIR/data_${dataset}.tar" -C "$DATASET_ROOT"
done
```

## Set up InternVL3-8B

This single-GPU example requires Linux, Conda, Git and access to the weights. Keep `DATASET_ROOT` from [Dataset setup](#dataset-setup) and choose a writable directory outside the repository for `BASE`.

```bash
export BASE="$HOME/rgbt-reproduction"
export MODEL=internvl3
export PREFIX="$BASE/envs/$MODEL"
export WORK="$BASE/work/$MODEL-rgb"

python evaluation/setup_model.py "$MODEL" show
python -m pip install huggingface_hub
python evaluation/setup_model.py "$MODEL" sources --sources "$BASE/sources"
python evaluation/setup_model.py "$MODEL" fetch --weights "$BASE/weights"
python evaluation/setup_model.py "$MODEL" check --weights "$BASE/weights" --sources "$BASE/sources" --hashes
python evaluation/setup_model.py "$MODEL" install --env "$PREFIX" --sources "$BASE/sources"
python evaluation/setup_model.py "$MODEL" doctor --env "$PREFIX" --sources "$BASE/sources"
python evaluation/setup_model.py "$MODEL" prepare --mode rgb --env "$PREFIX" \
  --weights "$BASE/weights" --sources "$BASE/sources" \
  --dataset-root "$DATASET_ROOT" --dest "$WORK"
```

Check [per-model setup](model-setup.md) for extra weights, patches and native extensions. The CPU checks verify launcher settings and package imports. Fresh GPU installations have yet to be tested for every method.

## Inference

### Full RGB evaluation

Each model ID has a separate launcher for each mode in [the launcher index](../configs/launchers.json). For example, `python run.py groundinggpt rgb --dry-run` prints the GroundingGPT RGB command. The default output directories are `runs/custom_official_rgb/<model>/full/`, `runs/custom_official_t/<model>/full/` and `runs/custom_official_rgbt/<model>/full/`.

Run InternVL3-8B on the five evaluation splits of RefFLIR, RefM3FD and RefMFAD.

```bash
CUDA_VISIBLE_DEVICES=0 python "$WORK/run.py" "$MODEL" rgb -- --splits val test testA testB testC
```

To resume an interrupted InternVL3 RGB run, append `--resume` to the same command in the same workspace.

### Optional installation check

To check model loading and prediction before a full run, you can run a single RGB query in a separate output directory.

```bash
CUDA_VISIBLE_DEVICES=0 python "$WORK/run.py" "$MODEL" rgb --smoke
```

This check uses the first RefFLIR test expression for `FLIR_09254.jpg`. It compares the predicted box and IoU with the [saved reference](../configs/smoke_rgb.json) and writes `comparison.json`. Exit code 3 indicates a different result or a missing box.

### Switching modes

Reuse the environment, data, code and weights. Prepare a separate workspace for each mode. This example previews the thermal command.

```bash
export MODE=t  # or rgbt or efficiency
export WORK="$BASE/work/$MODEL-$MODE"
python evaluation/setup_model.py "$MODEL" prepare --mode "$MODE" --env "$PREFIX" \
  --weights "$BASE/weights" --sources "$BASE/sources" \
  --dataset-root "$DATASET_ROOT" --dest "$WORK"
if [ "$MODE" = efficiency ]; then
  CUDA_VISIBLE_DEVICES=0 python "$WORK/run.py" "$MODEL" "$MODE" --dry-run
else
  CUDA_VISIBLE_DEVICES=0 python "$WORK/run.py" "$MODEL" "$MODE" --dry-run -- --splits val test testA testB testC
fi
```

Remove `--dry-run` to execute the selected launcher. Other methods may require multiple GPUs, different split options or [prior single-modality outputs](model-setup.md#prior-runs). Native flags follow `--`.

### Efficiency measurements

Each timing run loads the model once on one GPU, warms up on 20 RefFLIR training queries and times all 2,104 RGB test queries at batch size one. Compute estimates cover the first test query. The [efficiency CSV](../results/efficiency.csv) records the scope of each estimate and flags separate profiling runs. Accuracy comes from the RGB evaluation.

## Evaluation

Download `rgb.zip`, `t.zip`, `rgbt.zip`, `efficiency.zip` and `SHA256SUMS` from [Releases](https://github.com/lyf0801/RGBT-ZeroShot-Bench/releases) into a fresh checkout. From the repository root, verify the downloads and check the saved scores and timings on CPU.

```bash
(
  set -e
  sha256sum -c SHA256SUMS
  for bundle in rgb t rgbt efficiency; do
    unzip -nq "$bundle.zip"
  done
  python -m pip install -r requirements.txt
  python evaluation/metrics.py
  python evaluation/efficiency.py
)
```

To recompute IoUs and fine-grained scores, use the `DATASET_ROOT` you set in [Dataset setup](#dataset-setup).

```bash
python evaluation/metrics.py --annotations "$DATASET_ROOT"
```

### Full test viewer

To browse 10,124 test expressions across 5,556 image pairs, extract the three prediction archives and follow [Dataset setup](#dataset-setup) for both annotations and images.

```bash
python evaluation/build_full_viewer.py --dataset-root "$DATASET_ROOT"
```

Open `runs/full-test-viewer/index.html` in your browser. Keep the images and the adjacent `predictions/` folder in place.

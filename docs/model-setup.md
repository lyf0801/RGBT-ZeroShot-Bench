# Per-model setup

The [inference guide](inference.md) walks through a full RGB evaluation with InternVL3-8B. The same setup tool supports `rgb`, `t`, `rgbt` and `efficiency`. Use `show` to inspect a configuration before downloading files.

```bash
python evaluation/setup_model.py covlm show
python evaluation/setup_model.py internvl3 show
```

## How the environments work

Create one Conda environment per method. Select the mode at the `prepare` step to give each run an independent work directory. The [version table](../configs/environments/versions.csv) lists Python and package versions from RGB evaluation. Each [environment profile](../configs/environments/README.md) specifies any extra packages for the other modes. Select a method in the [model index](../MODEL_ZOO.md) to view its evaluation settings.

- `sources` checks out recorded Git revisions and applies benchmark patches to the new checkout. It leaves existing directories untouched. For DeepEyes, ObjEmbed, RexSeek and Youtu-VL, the listed commits reproduce the local Python files after any included patches. Their original checkout IDs were unavailable.
- `fetch` downloads supported snapshots into the weights directory. It verifies pinned files and reports manual assets with exit code 2. Read the upstream license and obtain any gated access first. Keep proprietary and merged weights local. Existing assets are preserved. Use `check --hashes` to verify their content against the [manifest](../configs/model_assets.json).
- `install` uses the recorded Python patch version, pip pins and separate extension versions. Its `--no-deps` installation preserves the captured set. Some original launchers layer packages from multiple environments. Their distribution metadata may disagree, and some wheels require a compatible CUDA toolkit and C++ compiler. Check `pip check` and `doctor` before relying on a new installation.
- `doctor` imports core packages on CPU and compares their versions with the local record. It cannot validate CUDA kernels, model code, numerical equivalence or support for all modes. If an exact package is unavailable, use the archived build where available and document any deviations.
- `prepare` creates a new workspace of local links and launcher files. Keep the selected prefix, sources, weights and dataset accessible. It generates the environment aliases used by the native wrappers. Existing working directories are protected. Use a separate destination for each experiment.

## Prior runs

Some native efficiency and RGB-T evaluators check earlier runs for protocol files, prompts or raw model outputs. Run `python evaluation/setup_model.py "$MODEL" show --mode efficiency` to list RGB directories explicitly referenced by the timing script. To reuse these, add `--rgb-runs "$BASE/work/$MODEL-rgb/runs"` to `prepare`. For RGB-T you can also add `--thermal-runs "$BASE/work/$MODEL-t/runs"`. Keep the original runs in place. Preparation links only the selected method's earlier runs. New predictions go into the new workspace.

DeepEyes and GroundingGPT efficiency checks use the complete native RGB run, including the training split. Qwen and CogVLM also check the RefFLIR training annotation digest. For these checks, run RGB with its default splits. The downloadable prediction files contain the evaluation splits only.

If the required `custom_official_rgb/<model>/full` run has a timestamped name, pass its exact folder name with `--rgb-run-id` alongside `--rgb-runs`. This only applies to efficiency runs. The tool never guesses which timestamp to use. EGM also needs the corresponding `.server_info.json` file next to the run directory.

Use `--dry-run` to print the launch command. To check the actual inputs without loading a model, use the native efficiency check where available. For example, in a prepared efficiency workspace, run `CUDA_VISIBLE_DEVICES=-1 python run.py lenna efficiency -- --check-only` or `CUDA_VISIBLE_DEVICES=-1 python run.py chatrex efficiency -- --plan-only`. ChatRex needs `full_aligned` only for the original runs that merged candidate boxes. New runs already apply the single-box policy.

The public result bundles support CPU verification. They contain the evaluated boxes and scores but omit native run metadata. An evaluator that requires a particular historical protocol may therefore need the original run directory even after a fresh RGB run.

## Additional assets

The [model index](../MODEL_ZOO.md) links to main and auxiliary assets. `show` prints the local filenames and instructions for the chosen method. Review upstream code before executing it.

| Method | Required step |
| --- | --- |
| GLIP-L and MM-GroundingDINO | Use the [included adapters](../adapters/README.md). Preparation creates a private MMDetection copy. No sibling baseline repository is needed. |
| Ferret and Shikra | Apply each official delta to its matching base model. Their Transformers builds use the recorded source revision. |
| GroundAnything and GroundingPI | Build the [service bundle](#service-bundles) before running `check`. |
| APE and other compiled detectors | Build the corresponding upstream CUDA operators in the selected prefix if the upstream project requires them. |
| CoVLM and GroundingPI | Retain the upstream Transformers code inside the checkout. |
| IoU-PD, Youtu-VL and Kosmos-2 | Preparation verifies reference files from the local checkpoint, upstream code or selected library. |
| LLaVA-OneVision-2 | `fetch` also retrieves two pinned source files for evaluation integrity checks. For offline use, transfer the weights directory including `.references/`. |
| RealVLG-R1 | `fetch` uses the pinned ModelScope snapshot and verifies each file. |
| NExT-Chat | Include the separate SAM checkpoint listed in the index. |
| LLMDet | Keep the snapshot's hidden `.cache/huggingface/download/` directory for RGB-T verification. `install` prepares NLTK resources. Use `prepare --nltk-data DIR` for an existing resource directory. |
| CogCoM, HiVG and MiniGPT-v2 | Follow `show` for the exact archive or checkpoint and its destination. Extract archives before running `check --hashes`. |
| SPHINX-v2-1k | `fetch` selects the five files in `finetune/mm/SPHINX/SPHINX-v2-1k/` and installs them directly in `sphinx-v2-1k/`. |

## Service bundles

GroundingPI and GroundAnything read the model from inside their respective source trees. For these two methods, set `MODEL` to `groundingpi` or `groundanything`, then set `PREFIX="$BASE/envs/$MODEL"`. Use a fresh source checkout. Follow this order before running `doctor` and `prepare` in the [inference guide](inference.md).

```bash
python evaluation/setup_model.py "$MODEL" sources --sources "$BASE/sources"
python evaluation/setup_model.py "$MODEL" fetch --weights "$BASE/weights"
python evaluation/setup_model.py "$MODEL" install --env "$PREFIX" --sources "$BASE/sources"
python evaluation/setup_model.py "$MODEL" bundle --env "$PREFIX" \
  --weights "$BASE/weights" --sources "$BASE/sources"
python evaluation/setup_model.py "$MODEL" check --hashes \
  --weights "$BASE/weights" --sources "$BASE/sources"
```

The setup tool extracts the upstream Transformers or SGLang archive. GroundingPI links its weight shards into `weights/vlm`. GroundAnything builds `weights/dlm_bundle_custom` with the upstream packager and needs about 10 GB of extra space. Keep the source and weight directories accessible. Both environments retain the recorded cuDNN 9.16.0.29 override for PyTorch 2.9.1. Installation checks the loaded runtime and reports unrelated dependency errors.

## Reusing archived environments

If you already have the original multi-environment bundle, keep its independent package trees. Point `--assets` at the parent of `.venvs/`, `vendor/` and `checkpoints/`, and `--conda` at the corresponding Conda installation. This route preserves the original layered imports. It is optional for readers setting up one method.

```bash
export DATASET_ROOT="/path/to/RGBT-Ground-Dataset"
python evaluation/prepare_workspace.py --source "$DATASET_ROOT" \
  --assets /path/to/assets --conda /path/to/miniconda3 \
  --destination /path/to/new-workspace
cd /path/to/new-workspace/RGBTGrounding/RGBT-ZeroShot-Bench
CUDA_VISIBLE_DEVICES=0 python run.py internvl3 rgb --smoke
```

This route needs the archived native packages, including compiled extensions. See `--help` for the optional external SAM and legacy GLIP checkpoint paths. The workspace uses isolated outputs. Published metrics remain unchanged.


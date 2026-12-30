# Model environments

Find a method in [versions.csv](versions.csv) or run `python evaluation/setup_model.py internvl3 show`. The `method` column matches the names in the results tables. Use the ID in `model` for commands. The [installation guide](../../docs/inference.md) uses a separate Conda prefix per method. Use the same prefix for RGB, thermal, RGB-T and efficiency.

Each [profile](models/) records the package versions imported during RGB evaluation in `rgb_imports`. Blank cells indicate unconfirmed versions. See `additional_packages` for other modes and `extensions` and `source_builds` for native code.

Use the dependency ID to find the matching requirements file. Two methods can share this file and still need different Python versions or native extensions. The [setup tool](../../evaluation/setup_model.py) selects the appropriate configuration.

`python run.py --check` validates the matrix, package pins and launcher mappings. `doctor` checks actual imports in a selected prefix. The RGB smoke test checks one image-expression pair. Neither check establishes reproducibility of every mode on a fresh system.

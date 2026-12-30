# Detection adapters

The GLIP-L evaluator includes the dual image loader, preprocessing pipeline, scoring, model wrapper and configs. Install MMDetection 3.3.0 and put the GLIP-L checkpoint and `bert-base-uncased/` under `checkpoints/`.

The MM-GroundingDINO adapter includes the Swin-L configuration and all its base configs. The evaluation used a revision of MMDetection with `use_autocast` support. Apply the supplied patch only to a private copy of 3.3.0. The launcher searches `vendor/mmgdino-runtime/` before the installed package. The model setup command builds that copy.

The MMDetection configuration files and changes in the patch are derived from [OpenMMLab MMDetection](https://github.com/open-mmlab/mmdetection) under the [Apache 2.0 license](LICENSE-MMDetection). The patch records the differences in the detector, text transform and EMA layer. No model parameters are included.

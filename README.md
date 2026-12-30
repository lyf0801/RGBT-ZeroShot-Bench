<a name="top"></a>
<h1 align="center">Benchmarking Zero-Shot RGB-Thermal Visual Grounding<br> with Multimodal Large Language Models</h1>

<p align="center">
  Yanfeng&nbsp;Liu<sup>1,2,3</sup> &nbsp;·&nbsp; Xingyu&nbsp;Chen<sup>2</sup> &nbsp;·&nbsp; Pinhan&nbsp;Fu<sup>1,3</sup> &nbsp;·&nbsp; Yanlun&nbsp;Peng<sup>3</sup> &nbsp;·&nbsp; Xianda&nbsp;Guo<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup> School of Computer Science, Wuhan University, Wuhan, China<br>
  <sup>2</sup> Zhongguancun Academy, Beijing, China &nbsp;&nbsp; <sup>3</sup>&nbsp;Great Wall Motor, Beijing, China
</p>
<p align="center">Contact &nbsp; <a href="mailto:liuyanfeng99@whu.edu.cn">liuyanfeng99@whu.edu.cn</a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.45206"><picture><source media="(max-width: 540px), (min-width: 768px) and (max-width: 840px)" srcset="docs/assets/mobile/arxiv.svg"><img width="12.65%" alt="arXiv" src="docs/assets/arxiv.svg"></picture></a><a
  href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#top"><picture><source media="(max-width: 540px), (min-width: 768px) and (max-width: 840px)" srcset="docs/assets/mobile/project.svg"><img width="19.57%" alt="Project Page" src="docs/assets/project.svg"></picture></a><a
  href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/"><picture><source media="(max-width: 540px), (min-width: 768px) and (max-width: 840px)" srcset="docs/assets/mobile/demo.svg"><img width="26.25%" alt="Explore predictions" src="docs/assets/demo.svg"></picture></a><a
  href="#results"><picture><source media="(max-width: 540px), (min-width: 768px) and (max-width: 840px)" srcset="docs/assets/mobile/tables.svg"><img width="14.79%" alt="Results" src="docs/assets/tables.svg"></picture></a><a
  href="MODEL_ZOO.md"><picture><source media="(max-width: 540px), (min-width: 768px) and (max-width: 840px)" srcset="docs/assets/mobile/models.svg"><img width="14.56%" alt="Models" src="docs/assets/models.svg"></picture></a><a
  href="#citation"><picture><source media="(max-width: 540px), (min-width: 768px) and (max-width: 840px)" srcset="docs/assets/mobile/cite.svg"><img width="11.69%" alt="Cite" src="docs/assets/cite.svg"></picture></a>
</p>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/hero.png">
    <img width="100%" src="docs/assets/reveal.webp" alt="Three independent RGB-T queries on a RefFLIR image. WeVisOne-VL-4B predicts one box per query. The dashed box marks the annotated target.">
  </picture>
</a>

**RGBT-ZeroShot-Bench** evaluates 76 models on RefFLIR, RefM3FD and RefMFAD using RGB, thermal and paired RGB-T inputs. Each referring expression asks for one bounding box. In the animation, WeVisOne-VL-4B locates the trailer, cyclist and sedan in three separate queries. All three predictions reach 0.5 IoU, and the last two also reach 0.7.

> **[Explore predictions](https://lyf0801.github.io/RGBT-ZeroShot-Bench/)** · Move the slider to reveal a box or compare two models on the same query.

[Running the models](#running-the-models) · [Model index](MODEL_ZOO.md) · [Full tables](#results) · [Efficiency](results/efficiency.md) · [Download&nbsp;Results](#download-results) · [Verification](#verification) · [BibTeX](paper.bib)

## Explore predictions

The viewer shows **450 queries** across **150 test scenes**, with 50 scenes per dataset. The leaderboard uses the full evaluation splits.

Try **person**, **car** or **bicycle**, or search the descriptions with your own keywords. Filter by weather, lighting, size or occlusion. To see every test prediction, <a href="docs/inference.md#full-test-viewer">open all 10,124 queries locally</a>.

- **Reveal boxes** — Select a sentence and move right to reveal its prediction (solid) and ground truth (dashed). **Overlay all** displays three independent predictions together.
- **RGB ↔ Thermal** — Slide between the two sensor views. To change what the model received, switch **Model input**.
- **Compare models** — Choose two methods and compare them side by side or with the slider. Expand **Compare all 76 models on this scene** to sort the predictions for one expression by IoU.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/#compare">
  <img src="docs/assets/comparison.png" width="100%" alt="For the same person by the tree in RefM3FD, WeVisOne-VL-4B scores 0.000 IoU and ObjEmbed-4B scores 0.723. The white dashed box is the annotation.">
</a>

In this RefM3FD scene, two people stand close together. The left prediction misses the annotated person entirely. The right prediction clears both thresholds. [Open this comparison](https://lyf0801.github.io/RGBT-ZeroShot-Bench/#compare) to inspect the other two expressions in the same scene.

The viewer overlays saved predictions on previews of [RGBT-GroundBench](https://github.com/crazyxiaoxi/RGBT-GroundBench) images. IoU uses the original box coordinates.

## Benchmark overview

<img width="100%" src="docs/assets/results.svg" alt="Paired input beats both single inputs for 51 of 76 methods on RefFLIR, 29 on RefM3FD and 12 on RefMFAD. Mean RGB-T Acc@0.5 is 81.1% on TestA, 58.0% on TestB and 38.5% on TestC.">

Only **eight methods** achieve higher Acc@0.5 with RGB-T than with both single inputs on all three test sets. The left chart uses unrounded scores. The right chart averages over models and datasets with equal weights. See [Main results](#main-results) for the TestA, TestB and TestC definitions.

## Model sources

The [model index](MODEL_ZOO.md) also lists the ID and package versions for each method.

<details>
<summary><strong>All 76 methods · code, publications and weights</strong></summary>

Select a model name for its evaluation settings. “Family paper” and “Family release” refer to the model series.

| Method | Code, papers, weights and auxiliary models |
|---|---|
| [GLIP-L](configs/protocols/glip_l.json) | [Code](https://github.com/microsoft/GLIP) · [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Li_Grounded_Language-Image_Pre-Training_CVPR_2022_paper.html) · [Weights](https://download.openmmlab.com/mmdetection/v3.0/glip/glip_l_mmdet-abfe026b.pth) · Aux. [BERT](https://huggingface.co/google-bert/bert-base-uncased) |
| [Kosmos-2](configs/protocols/kosmos2.json) | [Code](https://github.com/microsoft/unilm/tree/master/kosmos-2) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/e112a4671e8779aa9f640a0e3f81bd26-Abstract-Conference.html) · [Weights](https://huggingface.co/microsoft/kosmos-2-patch14-224) |
| [Shikra-7B](configs/protocols/shikra.json) | [Code](https://github.com/shikras/shikra) · [Paper](https://arxiv.org/abs/2306.15195) · [Delta](https://huggingface.co/shikras/shikra-7b-delta-v1) · Aux. [LLaMA base](https://huggingface.co/huggyllama/llama-7b) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) |
| [Ferret-13B](configs/protocols/ferret.json) | [Code](https://github.com/apple-aiml-research/ml-ferret) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fd6613131889a4b656206c50a8bd7790-Abstract-Conference.html) · [Delta](https://docs-assets.developer.apple.com/ml-research/models/ferret/ferret-13b/ferret-13b-delta.zip) · Aux. [Vicuna 13B base](https://huggingface.co/lmsys/vicuna-13b-v1.3) · [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| [MiniGPT-v2](configs/protocols/minigptv2.json) | [Code](https://github.com/Vision-CAIR/MiniGPT-4) · [Paper](https://arxiv.org/abs/2310.09478) · [Stage 3](https://drive.google.com/file/d/1HkoUUrjzFGn33cSiUkI-KcT-zysCynAz/view) · Aux. [Llama 2 Chat](https://huggingface.co/NousResearch/Llama-2-7b-chat-hf) · [EVA ViT-G](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth) |
| [PINK](configs/protocols/pink.json) | [Code](https://github.com/SY-Xuan/Pink) · [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Xuan_Pink_Unveiling_the_Power_of_Referential_Comprehension_for_Multi-modal_LLMs_CVPR_2024_paper.html) · [Weights](https://huggingface.co/SY-Xuan/Pink_RefCOCO) · Aux. [Llama 2 Chat](https://huggingface.co/NousResearch/Llama-2-7b-chat-hf) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) |
| [CogVLM-grounding-generalist-17B](configs/protocols/cogvlm.json) | [Code](https://github.com/zai-org/CogVLM) · [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dc06d4d2792265fb5454a6092bfd5c6a-Abstract-Conference.html) · [Weights](https://huggingface.co/zai-org/cogvlm-grounding-generalist-hf) · Aux. [Vicuna tokenizer](https://huggingface.co/lmsys/vicuna-7b-v1.5) |
| [CoVLM-2.8B](configs/protocols/covlm.json) | [Code](https://github.com/UMass-Embodied-AGI/CoVLM) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/47561f5e1dc53c7d119185e217b523d0-Abstract-Conference.html) · [Weights](https://huggingface.co/senfu/covlm-2.8b) · Aux. [Pythia config and tokenizer](https://huggingface.co/EleutherAI/pythia-2.8b) |
| [Florence-2-large-ft](configs/protocols/florence2.json) | [Model code](https://huggingface.co/microsoft/Florence-2-large-ft/tree/main) · [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Xiao_Florence-2_Advancing_a_Unified_Representation_for_a_Variety_of_Vision_CVPR_2024_paper.html) · [Weights](https://huggingface.co/microsoft/Florence-2-large-ft) |
| [LION-FlanT5-XXL](configs/protocols/lion.json) | [Code](https://github.com/JiuTian-VL/JiuTian-LION) · [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_LION_Empowering_Multimodal_Large_Language_Model_with_Dual-Level_Visual_Knowledge_CVPR_2024_paper.html) · [Weights](https://huggingface.co/daybreaksly/LION-FlanT5-XXL) · Aux. [Flan-T5-XXL](https://huggingface.co/google/flan-t5-xxl) · [RAM](https://huggingface.co/spaces/xinyu1205/recognize-anything/blob/7c76cec1377de0d46df8091a032c4b667aea4459/ram_swin_large_14m.pth) · [BERT](https://huggingface.co/google-bert/bert-base-uncased) · [EVA ViT-G](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth) |
| [NExT-Chat-7B-336](configs/protocols/nextchat.json) | [Code](https://github.com/NExT-ChatV/NExT-Chat) · [Paper](https://proceedings.mlr.press/v235/zhang24bu.html) · [Weights](https://huggingface.co/AoZhang/nextchat-7b-336) · Aux. [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) · [SAM ViT-H](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) |
| [SPHINX-v2-1k](configs/protocols/sphinx.json) | [Code](https://github.com/Alpha-VLLM/LLaMA2-Accessory/tree/main/SPHINX) · [DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) · [Family paper](https://link.springer.com/chapter/10.1007/978-3-031-73033-7_3) · [v2-1k](https://huggingface.co/Alpha-VLLM/LLaMA2-Accessory/tree/3a2dd5e1ae911312aad5be7fe61206da2167064a/finetune/mm/SPHINX/SPHINX-v2-1k) |
| [APE-L_D](configs/protocols/ape.json) | [Code](https://github.com/shenyunhang/APE) · [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Aligning_and_Prompting_Everything_All_at_Once_for_Universal_Visual_CVPR_2024_paper.html) · [APE-L_D](https://huggingface.co/shenyunhang/APE/blob/6ee15cf54c3930528ac49be165b45d5bcb1f4fd9/configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k_mdl_20230829_162438/model_final.pth) |
| [CogAgent-chat-18B](configs/protocols/cogagent.json) | [Code](https://github.com/zai-org/CogVLM) · [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Hong_CogAgent_A_Visual_Language_Model_for_GUI_Agents_CVPR_2024_paper.html) · [Weights](https://huggingface.co/zai-org/cogagent-chat-hf) · Aux. [Vicuna tokenizer](https://huggingface.co/lmsys/vicuna-7b-v1.5) |
| [Lenna-7B](configs/protocols/lenna.json) | [Code](https://github.com/Meituan-AutoML/Lenna) · [Paper](https://doi.org/10.1109/icassp49660.2025.10888428) · [Weights](https://huggingface.co/mtgv/Lenna-7B) · Aux. [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) · [BERT](https://huggingface.co/google-bert/bert-base-uncased) |
| [LLaVA-Grounding-v0-7B](configs/protocols/llava_grounding.json) | [Code](https://github.com/UX-Decoder/LLaVA-Grounding) · [Paper](https://link.springer.com/chapter/10.1007/978-3-031-72775-7_2) · [Weights](https://huggingface.co/Haozhangcx/llava_grounding_gd_vp) · Aux. [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) |
| [Grounding&shy;GPT](configs/protocols/groundinggpt.json) | [Code](https://github.com/lzw-lzw/GroundingGPT) · [Paper](https://aclanthology.org/2024.acl-long.360/) · [Weights](https://huggingface.co/zwli/GroundingGPT) · Aux. [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) · [EVA ViT-G](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth) · [ImageBind](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth) |
| [MM-Grounding&shy;DINO Swin-L](configs/protocols/mmgdino_swin_l.json) | [Code](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino) · [Paper](https://arxiv.org/abs/2401.02361) · [Weights](https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth) · Aux. [BERT](https://huggingface.co/google-bert/bert-base-uncased) |
| [ASMv2-13B](configs/protocols/asmv2.json) | [Code](https://github.com/OpenGVLab/all-seeing/tree/main/all-seeing-v2) · [Paper](https://link.springer.com/chapter/10.1007/978-3-031-73414-4_27) · [Weights](https://huggingface.co/OpenGVLab/ASMv2) · Aux. [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| [CogCoM-grounding-17B](configs/protocols/cogcom.json) | [Code](https://github.com/zai-org/CogCoM) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1dcee1cd6890ab7fcdf173ec10526da9-Abstract-Conference.html) · [SAT archive](https://huggingface.co/qijimrc/CogCoM/blob/32c4c557bb639064a2773266ff3c73efeab01480/cogcom-grounding-17b.zip) · Aux. [Vicuna tokenizer](https://huggingface.co/lmsys/vicuna-7b-v1.5) |
| [VisCoT-13B](configs/protocols/viscot.json) | [Code](https://github.com/deepcs233/Visual-CoT) · [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0ff38d72a2e0aa6dbe42de83a17b2223-Abstract-Datasets_and_Benchmarks_Track.html) · [Weights](https://huggingface.co/deepcs233/VisCoT-13b-336) · Aux. [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| [Groma-7B](configs/protocols/groma.json) | [Code](https://github.com/FoundationVision/Groma) · [Paper](https://link.springer.com/chapter/10.1007/978-3-031-72658-3_24) · [Weights](https://huggingface.co/FoundationVision/groma-7b-finetune) |
| [HiVG-L](configs/protocols/hivg.json) | [Code](https://github.com/linhuixiao/HiVG) · [Paper](https://doi.org/10.1145/3664647.3681071) · [Mixup L](https://drive.google.com/file/d/1H_tv9QcDK712Ie9flLgSCZmmj0HEcjb8/view) · Aux. [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) |
| [VisionLLMv2](configs/protocols/visionllmv2.json) | [Code](https://github.com/OpenGVLab/VisionLLM) · [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/81a60d18e010b27b36cd465c6604b915-Abstract-Conference.html) · [Weights](https://huggingface.co/OpenGVLab/VisionLLMv2) |
| [InternVL2-8B](configs/protocols/internvl2.json) | [Code](https://github.com/OpenGVLab/InternVL) · [Release](https://internvl.github.io/blog/2024-07-02-InternVL-2.0/) · [Weights](https://huggingface.co/OpenGVLab/InternVL2-8B) |
| [Qwen2-VL-7B](configs/protocols/qwen2vl.json) | [Family code](https://github.com/QwenLM/Qwen3-VL) · [Imple&shy;mentation](https://github.com/huggingface/transformers/tree/v4.57.1/src/transformers/models/qwen2_vl) · [Paper](https://arxiv.org/abs/2409.12191) · [Weights](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) |
| [Griffon-G-27B](configs/protocols/griffong.json) | [Code](https://github.com/jefferyZhan/Griffon) · [Paper](https://doi.org/10.1016/j.inffus.2026.105052) · [Weights](https://huggingface.co/JefferyZhan/Griffon-G-gemma2-27B) · Aux. [CLIP 1022](https://huggingface.co/JefferyZhan/clip-vit-large-path14-336_to_1022) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) |
| [OneRef-L](configs/protocols/oneref.json) | [Code](https://github.com/linhuixiao/OneRef) · [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/fcd812a51b8f8d05cfea22e3c9c4b369-Abstract-Conference.html) · [UNC+G](https://huggingface.co/linhuixiao/OneRef/blob/36424493c9d0b99904b4f029e71eba62c19b7e93/rec_mixup_grounding_pretraining_large_unc%2Bg.pth) · Aux. [BEiT-3 tokenizer](https://huggingface.co/linhuixiao/OneRef/blob/36424493c9d0b99904b4f029e71eba62c19b7e93/beit3_checkpoints/beit3.spm) |
| [ChatRex-7B](configs/protocols/chatrex.json) | [Code](https://github.com/IDEA-Research/ChatRex) · [Paper](https://arxiv.org/abs/2411.18363) · [Weights](https://huggingface.co/IDEA-Research/ChatRex-7B) · Aux. [UPN-Large](https://github.com/IDEA-Research/ChatRex/releases/download/upn-large/upn_large.pth) |
| [DeepSeek-VL2](configs/protocols/deepseekvl2.json) | [Code](https://github.com/deepseek-ai/DeepSeek-VL2) · [Paper](https://arxiv.org/abs/2412.10302) · [Weights](https://huggingface.co/deepseek-ai/deepseek-vl2) |
| [InternVL2.5-8B](configs/protocols/internvl25.json) | [Code](https://github.com/OpenGVLab/InternVL) · [Paper](https://arxiv.org/abs/2412.05271) · [Weights](https://huggingface.co/OpenGVLab/InternVL2_5-8B) |
| [LLMDet-L](configs/protocols/llmdet.json) | [Code](https://github.com/iSEE-Laboratory/LLMDet) · [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_LLMDet_Learning_Strong_Open-Vocabulary_Object_Detectors_under_the_Supervision_of_CVPR_2025_paper.html) · [Weights](https://huggingface.co/iSEE-Laboratory/llmdet_large) |
| [Migician-7B](configs/protocols/migician.json) | [Code](https://github.com/thunlp/Migician) · [Paper](https://aclanthology.org/2025.findings-acl.512/) · [Weights](https://huggingface.co/Michael4933/Migician) |
| [Qwen2.5-VL-7B](configs/protocols/qwen25vl.json) | [Family code](https://github.com/QwenLM/Qwen3-VL) · [Imple&shy;mentation](https://github.com/huggingface/transformers/tree/v4.57.1/src/transformers/models/qwen2_5_vl) · [Paper](https://arxiv.org/abs/2502.13923) · [Weights](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| [RexSeek-3B](configs/protocols/rexseek.json) | [RexSeek](https://github.com/IDEA-Research/RexSeek) · [Grounding&shy;DINO](https://github.com/IDEA-Research/GroundingDINO) · [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_Referring_to_Any_Person_ICCV_2025_paper.html) · [Weights](https://huggingface.co/IDEA-Research/RexSeek-3B) · Aux. [Grounding DINO Swin-T](https://huggingface.co/ShilongLiu/GroundingDINO) · [BERT](https://huggingface.co/google-bert/bert-base-uncased) · [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| [UFO-InternVL2.5-8B-REC](configs/protocols/ufo.json) | [Code](https://github.com/nnnth/UFO) · [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/78a241e1d2ff2366af8cc9a459875a01-Abstract-Conference.html) · [Weights](https://huggingface.co/kanashi6/UFO) · Aux. [InternVL2.5 base](https://huggingface.co/OpenGVLab/InternVL2_5-8B) |
| [Vision-R1-7B](configs/protocols/visionr1.json) | [Code](https://github.com/jefferyZhan/Griffon/tree/master/Vision-R1) · [Paper](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhan_Vision-R1_Evolving_Human-Free_Alignment_in_Large_Vision-Language_Models_via_Vision-Guided_CVPRF_2026_paper.html) · [Weights](https://huggingface.co/JefferyZhan/Qwen2.5-VL-7B-Instruct-Vision-R1) |
| [VPP-LLaVA-13B](configs/protocols/vpp_llava.json) | [Code](https://github.com/WayneTomas/VPP-LLaVA) · [Paper](https://doi.org/10.1109/TMM.2026.3654372) · [Weights](https://huggingface.co/wayneicloud/VPP-LLaVA-13b) · Aux. [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) · [DETR-R101](https://dl.fbaipublicfiles.com/detr/detr-r101-dc5-a2e86def.pth) |
| [InternVL3-8B](configs/protocols/internvl3.json) | [Code](https://github.com/OpenGVLab/InternVL) · [Paper](https://arxiv.org/abs/2504.10479) · [Weights](https://huggingface.co/OpenGVLab/InternVL3-8B) |
| [PR1-Grounding-2B](configs/protocols/pr1.json) | [Code](https://github.com/linkangheng/PR1) · [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/880ee6e23b6ee548ebcccafe0ef0f513-Abstract-Conference.html) · [Weights](https://huggingface.co/Kangheng/PR1-Qwen2-VL-2B-Grounding) |
| [VLM-R1-REC-3B](configs/protocols/vlmr1.json) | [Code](https://github.com/om-ai-lab/VLM-R1) · [Paper](https://arxiv.org/abs/2504.07615) · [Weights](https://huggingface.co/om-ai-lab/Qwen2.5VL-3B-VLM-R1-REC-500steps) |
| [DeepEyes-7B](configs/protocols/deepeyes.json) | [Code](https://github.com/Visual-Agent/DeepEyes) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cdb347d7516d52a9280ea9d6708911f6-Abstract-Conference.html) · [Weights](https://huggingface.co/ChenShawn/DeepEyes-7B) |
| [UniVG-R1](configs/protocols/univgr1.json) | [Code](https://github.com/AMAP-ML/UniVG-R1) · [Paper](https://arxiv.org/abs/2505.14231) · [Weights](https://huggingface.co/GD-ML/UniVG-R1) |
| [Vision&shy;Reasoner-7B](configs/protocols/visionreasoner.json) | [Code](https://github.com/JIA-Lab-research/VisionReasoner) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/97c2f0fac182353062d304d0322ae285-Abstract-Conference.html) · [Weights](https://huggingface.co/Ricky06662/VisionReasoner-7B) |
| [TreeVGR-7B](configs/protocols/treevgr.json) | [Code](https://github.com/Haochen-Wang409/TreeVGR) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f09ab24aa37ae2664b3d923cdb0319b5-Abstract-Conference.html) · [Weights](https://huggingface.co/HaochenWang/TreeVGR-7B) |
| [InternVL3.5-8B](configs/protocols/internvl35.json) | [Code](https://github.com/OpenGVLab/InternVL) · [Paper](https://arxiv.org/abs/2508.18265) · [Weights](https://huggingface.co/OpenGVLab/InternVL3_5-8B) |
| [Ovis2.5-9B](configs/protocols/ovis25.json) | [Code](https://huggingface.co/ATH-MaaS/Ovis2.5-9B/tree/main) · [Paper](https://arxiv.org/abs/2508.11737) · [Weights](https://huggingface.co/ATH-MaaS/Ovis2.5-9B) |
| [Keye-VL-1.5-8B](configs/protocols/keye15.json) | [Code](https://github.com/Kling-Keye/Keye) · [Paper](https://arxiv.org/abs/2509.01563) · [Weights](https://huggingface.co/Kling-Keye-Official/Keye-VL-1_5-8B) |
| [MiniCPM-V-4.5](configs/protocols/minicpm45.json) | [Inference guide](https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/inference/minicpm-v4_5_grounding.md) · [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_MiniCPM-V_4.5_Cooking_Efficient_MLLMs_via_Architecture_Data_and_Training_CVPR_2026_paper.html) · [Weights](https://huggingface.co/openbmb/MiniCPM-V-4_5) |
| [Rex-Omni](configs/protocols/rexomni.json) | [Code](https://github.com/IDEA-Research/Rex-Omni) · [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Detect_Anything_via_Next_Point_Prediction_CVPR_2026_paper.html) · [Weights](https://huggingface.co/IDEA-Research/Rex-Omni) |
| [Qwen3-VL-8B](configs/protocols/qwen3vl.json) | [Code](https://github.com/QwenLM/Qwen3-VL) · [Paper](https://arxiv.org/abs/2511.21631) · [Weights](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| [Qwen3-VL-2B](configs/protocols/qwen3vl_2b.json) | [Code](https://github.com/QwenLM/Qwen3-VL) · [Paper](https://arxiv.org/abs/2511.21631) · [Weights](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |
| [Qwen3-VL-4B](configs/protocols/qwen3vl_4b.json) | [Code](https://github.com/QwenLM/Qwen3-VL) · [Paper](https://arxiv.org/abs/2511.21631) · [Weights](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| [Artemis-3B](configs/protocols/artemis.json) | [Code](https://github.com/WayneTomas/Artemis) · [Paper](https://proceedings.mlr.press/v306/tang26u.html) · [Weights](https://huggingface.co/wayneicloud/Artemis-3B) |
| [GLM-4.6V-Flash-9B](configs/protocols/glm46v_nothinking.json) | [Code](https://github.com/zai-org/GLM-V) · [Family paper](https://arxiv.org/abs/2507.01006) · [Weights](https://huggingface.co/zai-org/GLM-4.6V-Flash) |
| [WeDetect-Ref-4B](configs/protocols/wedetect.json) | [Code](https://github.com/WeChatCV/WeDetect) · [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Fu_WeDetect_Fast_Open-Vocabulary_Object_Detection_as_Retrieval_CVPR_2026_paper.html) · [Weights](https://huggingface.co/fushh7/WeDetect-Ref-4B) · Aux. [WeDetect-Base-Uni](https://huggingface.co/fushh7/WeDetect) |
| [EGM-8B](configs/protocols/egm8b.json) | [Code](https://github.com/NVlabs/EGM) · [Paper](https://link.springer.com/chapter/10.1007/978-3-032-37044-0_17) · [Weights](https://huggingface.co/nvidia/EGM-8B) |
| [Youtu-VL-4B-Instruct](configs/protocols/youtuvl.json) | [Code](https://github.com/TencentCloudADP/youtu-vl) · [Paper](https://arxiv.org/abs/2601.19798) · [Weights](https://huggingface.co/tencent/Youtu-VL-4B-Instruct) |
| [ObjEmbed-4B](configs/protocols/objembed.json) | [Code](https://github.com/WeChatCV/ObjEmbed) · [Paper](https://proceedings.mlr.press/v306/fu26p.html) · [Weights](https://huggingface.co/fushh7/ObjEmbed-4B) · Aux. [WeDetect-Base-Uni](https://huggingface.co/fushh7/WeDetect) |
| [Qwen3.5-9B](configs/protocols/qwen35.json) | [Family code](https://github.com/QwenLM/Qwen3.8) · [Imple&shy;mentation](https://github.com/huggingface/transformers/tree/v5.9.0/src/transformers/models/qwen3_5) · [Family release](https://qwen.ai/blog?id=qwen3.5) · [Weights](https://huggingface.co/Qwen/Qwen3.5-9B) |
| [Qwen3.5-0.8B](configs/protocols/qwen35_08b.json) | [Family code](https://github.com/QwenLM/Qwen3.8) · [Imple&shy;mentation](https://github.com/huggingface/transformers/tree/v5.9.0/src/transformers/models/qwen3_5) · [Family release](https://qwen.ai/blog?id=qwen3.5) · [Weights](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| [RealVLG-R1-GSPO-Bbox-3B](configs/protocols/realvlgr1.json) | [Code](https://github.com/lif314/RealVLG-R1) · [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Li_RealVLG-R1_A_Large-Scale_Real-World_Visual-Language_Grounding_Benchmark_for_Robotic_Perception_CVPR_2026_paper.html) · [Weights](https://modelscope.cn/models/cslinfeili/RealVLG-R1_GSPO_Bbox_3B) |
| [Locate&shy;Anything](configs/protocols/locateanything.json) | [Code](https://github.com/NVlabs/Eagle) · [Paper](https://link.springer.com/chapter/10.1007/978-3-032-37718-0_20) · [Weights](https://huggingface.co/nvidia/LocateAnything-3B) |
| [LLaVA-OneVision-2-8B-Instruct](configs/protocols/onevision2.json) | [Code](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/tree/2.0) · [Paper](https://arxiv.org/abs/2605.25979) · [Weights](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct) |
| [Gemma4-E4B-it](configs/protocols/gemma4_e4b.json) | [Imple&shy;mentation](https://github.com/huggingface/transformers/tree/v5.10.1/src/transformers/models/gemma4) · [Paper](https://arxiv.org/abs/2607.02770) · [Weights](https://huggingface.co/google/gemma-4-E4B-it) |
| [IoU-PD](configs/protocols/ioupd.json) | [Code](https://github.com/xyzzzh/IoU-PD) · [Paper](https://arxiv.org/abs/2607.15732) · [Weights](https://huggingface.co/xyzzzh/IoU-PD) |
| [Moon&shy;dream3.1-9B-A2B](configs/protocols/moondream31.json) | [Code](https://github.com/m87-labs/moondream) · [Release](https://moondream.ai/blog/moondream-3-1-beyond-benchmarks) · [Weights](https://huggingface.co/moondream/moondream3.1-9B-A2B) |
| [OP-HRG-Qwen3VL-4B](configs/protocols/ophrg.json) | [Code](https://github.com/sajeedmehrab/op-hrg) · [Paper](https://link.springer.com/chapter/10.1007/978-3-032-37383-0_34) · [Weights](https://huggingface.co/ksmehrab/op-hrg-qwen3vl4b-instruct) |
| [VLX-Seek-1.5-10B](configs/protocols/vlxseek.json) | [VLX-Seek](https://github.com/om-ai-lab/VLX-Seek) · [WeDetect](https://github.com/WeChatCV/WeDetect) · [Release](https://om-ai-lab.github.io/2026_07_06_vlx_seek_1_5_en.html) · [Weights](https://huggingface.co/om-ai-lab/VLX-Seek-1.5-10B) · Aux. [WeDetect-Base-Uni](https://huggingface.co/fushh7/WeDetect) |
| [Hi-Token-3B](configs/protocols/hitoken.json) | [Code](https://github.com/xyzzzh/Hi-Token) · [Paper](https://arxiv.org/abs/2608.03471) · [Weights](https://huggingface.co/xyzzzh/Hi-Token) |
| [Qwen3.8-27B](configs/protocols/qwen38.json) | [Code](https://github.com/QwenLM/Qwen3.8) · [Family release](https://qwen.ai/blog?id=qwen3.8) · [Weights](https://huggingface.co/Qwen/Qwen3.8-27B) |
| [Ground&shy;Anything](configs/protocols/groundanything.json) | [Code](https://github.com/groundingpi/GroundAnything) · [Paper](https://arxiv.org/abs/2609.39600) · [Weights](https://huggingface.co/GroundingPI/GroundAnything) |
| [Grounding&shy;PI-4B](configs/protocols/groundingpi.json) | [Code](https://github.com/groundingpi/GroundingPI) · [Paper](https://arxiv.org/abs/2609.39601) · [Weights](https://huggingface.co/GroundingPI/GroundingPI) |
| [Jag](configs/protocols/jag.json) | [Code](https://github.com/xyzzzh/Jag) · [Paper](https://arxiv.org/abs/2610.13239) · [Weights](https://huggingface.co/xyzzzh/Jag) |
| [LOCUS-2B](configs/protocols/locus.json) | [Code](https://github.com/muhammad-talha-ad/LOCUS) · [Paper](https://arxiv.org/abs/2610.35053) · [Weights](https://huggingface.co/MTalha2001/LOCUS-2B) · Aux. [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |
| [WeVisOne-VL-4B](configs/protocols/wevisone.json) | [Code](https://github.com/Tencent/WeVisOne-VL) · [Paper](https://arxiv.org/abs/2610.31329) · [Weights](https://huggingface.co/tencent/WeVisOne-VL-4B) |

</details>

## Results

Tables 2–7 and 9–14 follow the report’s numbering and column order and include all 76 methods by release date. Expand a table to see the scores. Select it to open a searchable text version. **Bold** marks the highest displayed score in each column, including ties.

- **Acc@0.5** &nbsp; [RGB](#table-2) · [Thermal](#table-3) · [RGB-T](#table-4)
- **Acc@0.7** &nbsp; [RGB](#table-5) · [Thermal](#table-6) · [RGB-T](#table-7)
- **Efficiency** &nbsp; [RefFLIR RGB](results/efficiency.md)
- **RGB-T scenes** &nbsp; [RefFLIR](#table-9) · [RefM3FD](#table-10) · [RefMFAD](#table-11)
- **RGB-T conditions** &nbsp; [Weather](#table-12) · [Illumination](#table-13) · [Size and occlusion](#table-14)

Downloadable scores and exact counts are available for [RGB](results/rgb.csv), [thermal](results/thermal.csv), [RGB-T](results/rgbt.csv) and [fine-grained subsets](results/fine_grained.csv).

## Main results

Acc@0.5 and Acc@0.7 report the percentage of expressions for which the predicted box reaches the specified intersection over union (IoU) threshold. Missing predictions count as misses. Scores are rounded once from the hit counts to one decimal place.

**Val** and **Test** denote the validation and full test sets. **TestA** covers normal-sized targets under normal or strong illumination, **TestB** covers weak or very weak illumination, and **TestC** covers small targets. Evaluate each split independently using its official annotations.

Release months follow the report's convention of using the cited paper, project announcement or checkpoint. See the [model index](MODEL_ZOO.md) for sources.

<a name="table-2"></a>

<details>
<summary><strong>Table 2. RGB · Acc@0.5</strong></summary>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-2"><img src="docs/assets/tables/table-2.svg" width="100%" alt="Table 2. RGB · Acc@0.5 · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-3"></a>

<details>
<summary><strong>Table 3. Thermal · Acc@0.5</strong></summary>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-3"><img src="docs/assets/tables/table-3.svg" width="100%" alt="Table 3. Thermal · Acc@0.5 · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-4"></a>

<details>
<summary><strong>Table 4. RGB-T · Acc@0.5</strong></summary>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-4"><img src="docs/assets/tables/table-4.svg" width="100%" alt="Table 4. RGB-T · Acc@0.5 · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-5"></a>

<details>
<summary><strong>Table 5. RGB · Acc@0.7</strong></summary>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-5"><img src="docs/assets/tables/table-5.svg" width="100%" alt="Table 5. RGB · Acc@0.7 · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-6"></a>

<details>
<summary><strong>Table 6. Thermal · Acc@0.7</strong></summary>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-6"><img src="docs/assets/tables/table-6.svg" width="100%" alt="Table 6. Thermal · Acc@0.7 · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-7"></a>

<details>
<summary><strong>Table 7. RGB-T · Acc@0.7</strong></summary>

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-7"><img src="docs/assets/tables/table-7.svg" width="100%" alt="Table 7. RGB-T · Acc@0.7 · 76 methods"></a>

[Back to results](#results)

</details>

## Fine-grained results

Tables 9–14 report RGB-T Acc@0.5 (%) on subsets of each test set. The *Expressions* row gives the sample count for each column. A slash marks an empty subset.

<a name="table-9"></a>

<details>
<summary><strong>Table 9. RefFLIR · Scene types</strong></summary>

UB = Urban, SU = Suburban, RR = Rural, HW = Highway, RS = Residential, ID = Industrial, PL = Parking, IT = Intersection, TN = Tunnel, BG = Bridge, CP = Campus, MK = Market, WF = Waterfront.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-9"><img src="docs/assets/tables/table-9.svg" width="100%" alt="Table 9. RefFLIR · Scene types · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-10"></a>

<details>
<summary><strong>Table 10. RefM3FD · Scene types</strong></summary>

UB = Urban, SU = Suburban, RR = Rural, HW = Highway, RS = Residential, ID = Industrial, PL = Parking, IT = Intersection, TN = Tunnel, BG = Bridge, CP = Campus, MK = Market, WF = Waterfront.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-10"><img src="docs/assets/tables/table-10.svg" width="100%" alt="Table 10. RefM3FD · Scene types · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-11"></a>

<details>
<summary><strong>Table 11. RefMFAD · Scene types</strong></summary>

UB = Urban, SU = Suburban, RR = Rural, HW = Highway, RS = Residential, ID = Industrial, PL = Parking, IT = Intersection, TN = Tunnel, BG = Bridge, CP = Campus, MK = Market, WF = Waterfront.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-11"><img src="docs/assets/tables/table-11.svg" width="100%" alt="Table 11. RefMFAD · Scene types · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-12"></a>

<details>
<summary><strong>Table 12. Weather conditions</strong></summary>

FY = Foggy, RY = Rainy, SY = Sunny, CY = Cloudy.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-12"><img src="docs/assets/tables/table-12.svg" width="100%" alt="Table 12. Weather conditions · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-13"></a>

<details>
<summary><strong>Table 13. Illumination levels</strong></summary>

VL = Very Weak, WL = Weak, NL = Normal, SL = Strong.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-13"><img src="docs/assets/tables/table-13.svg" width="100%" alt="Table 13. Illumination levels · 76 methods"></a>

[Back to results](#results)

</details>

<a name="table-14"></a>

<details>
<summary><strong>Table 14. Target size and occlusion</strong></summary>

NS = Normal Size, SS = Small Size, PO = Partial Occlusion, HO = Heavy Occlusion.

<a href="https://lyf0801.github.io/RGBT-ZeroShot-Bench/readme.html#table-14"><img src="docs/assets/tables/table-14.svg" width="100%" alt="Table 14. Target size and occlusion · 76 methods"></a>

[Back to results](#results)

</details>

## Efficiency

**[Table 8 · RGB efficiency measurements](results/efficiency.md)** · [CSV](results/efficiency.csv)

Each method processes 2,104 RefFLIR RGB test queries at batch size one after 20 warm-up queries. The report pairs these [measurements](docs/inference.md#efficiency-measurements) with accuracy from the [RGB evaluation](results/rgb.csv).

## Running the models

**Install one environment per method.** Use the [package versions](configs/environments/versions.csv) from that method’s RGB evaluation for RGB, thermal, RGB-T and efficiency runs.

Find your model ID and weights in the [model index](MODEL_ZOO.md). To inspect the Python version, dependencies and required assets for InternVL3-8B, run:

```bash
python evaluation/setup_model.py internvl3 show
```

The [inference guide](docs/inference.md) walks through all five evaluation splits on the three datasets using InternVL3-8B. For other models, check the [model-specific requirements](docs/model-setup.md) before downloading weights.

## Download Results

All four archives cover 76 models. Each prediction archive contains 1,866,560 predictions across Val, Test, TestA, TestB and TestC on RefFLIR, RefM3FD and RefMFAD. The efficiency archive covers RGB inference on the RefFLIR test set.

| Results | Download |
| --- | --- |
| RGB predictions | [rgb.zip](https://github.com/lyf0801/RGBT-ZeroShot-Bench/releases/download/v1.0/rgb.zip) |
| Thermal predictions | [t.zip](https://github.com/lyf0801/RGBT-ZeroShot-Bench/releases/download/v1.0/t.zip) |
| RGB-T predictions | [rgbt.zip](https://github.com/lyf0801/RGBT-ZeroShot-Bench/releases/download/v1.0/rgbt.zip) |
| RGB efficiency | [efficiency.zip](https://github.com/lyf0801/RGBT-ZeroShot-Bench/releases/download/v1.0/efficiency.zip) |

## Verification

Save the [four ZIP files](#download-results) and [SHA256SUMS](https://github.com/lyf0801/RGBT-ZeroShot-Bench/releases/download/v1.0/SHA256SUMS) in the root of a fresh checkout. Run the commands below from that directory with Python 3.10 or later. Verification runs on CPU without model weights.

The [prediction manifest](results/predictions.csv) lists record counts and checksums for all 3,420 JSONL files containing 5,599,680 predictions. Paths are relative to `artifacts/` after extraction.

~~~bash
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
~~~

To recompute IoUs and fine-grained scores, set `DATASET_ROOT` to the folder containing `rgbtvg_flir/`, `rgbtvg_m3fd/` and `rgbtvg_mfad/` after [extracting the annotations](docs/inference.md#dataset-setup).

~~~bash
export DATASET_ROOT="/path/to/RGBT-Ground-Dataset"
python evaluation/metrics.py --annotations "$DATASET_ROOT"
~~~

To score your own JSONL file, supply one record per expression. Use its zero-based split `index` and `pred_xyxy` in original image pixels as `[x1, y1, x2, y2]`. Use `null` for a missing box.

~~~bash
export DATASET_ROOT="/path/to/RGBT-Ground-Dataset"
python evaluation/metrics.py --input predictions.jsonl --annotations "$DATASET_ROOT" \
  --dataset rgbtvg_flir --split test
~~~

## Citation

If you use the benchmark, code or predictions, please cite our [technical report](https://arxiv.org/abs/2612.45206).

~~~bibtex
@article{liu2026benchmarking,
  title={Benchmarking Zero-Shot {RGB-Thermal} Visual Grounding with Multimodal Large Language Models},
  author={Liu, Yanfeng and Chen, Xingyu and Fu, Pinhan and Peng, Yanlun and Guo, Xianda},
  journal={arXiv preprint arXiv:2612.45206},
  year={2026},
  eprint={2612.45206},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.45206}
}
~~~

[Download BibTeX](paper.bib) · [Back to top](#top)

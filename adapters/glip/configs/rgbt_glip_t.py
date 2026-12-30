"""GLIP-T full pretraining: O365 + GoldG + CC3M + SBU, RGB-T mean.

Architecture follows MMDetection v3.3.0
glip_atss_swin-t_fpn_dyhead_pretrain_obj365-goldg-cc3m-sub.py.
This is GLIP v1, not GLIPv2; the Large config is left unchanged.
"""
default_scope = 'mmdet'
custom_imports = dict(imports=['rgbt_glip'], allow_failed_imports=False)

model = dict(
    type='DualGLIP', pretrained=None, audit_path=None,
    data_preprocessor=dict(
        type='RGBTDetDataPreprocessor',
        mean=[103.53, 116.28, 123.675] * 2,
        std=[57.375, 57.12, 58.395] * 2, pad_size_divisor=32),
    backbone=dict(
        type='SwinTransformer', embed_dims=96, depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4,
        qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
        drop_path_rate=0.2, patch_norm=True, out_indices=(1, 2, 3),
        with_cp=True, convert_weights=False),
    neck=dict(
        type='FPN', in_channels=[192, 384, 768], out_channels=256,
        start_level=0, relu_before_extra_convs=True,
        add_extra_convs='on_output', num_outs=5),
    bbox_head=dict(
        type='ATSSVLFusionHead', lang_model_name='bert-base-uncased',
        num_classes=80, in_channels=256, feat_channels=256,
        early_fuse=True, num_dyhead_blocks=6, use_checkpoint=True,
        anchor_generator=dict(
            type='AnchorGenerator', ratios=[1.0], octave_base_scale=8,
            scales_per_octave=1, strides=[8, 16, 32, 64, 128], center_offset=0.5),
        bbox_coder=dict(type='DeltaXYWHBBoxCoderForGLIP',
                        target_means=[0., 0., 0., 0.],
                        target_stds=[0.1, 0.1, 0.2, 0.2]),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0,
                      alpha=0.25, loss_weight=1.0),
        loss_bbox=dict(type='GIoULoss', loss_weight=2.0),
        loss_centerness=dict(type='CrossEntropyLoss', use_sigmoid=True,
                             loss_weight=1.0)),
    language_model=dict(type='BertModel', name='bert-base-uncased',
                        max_tokens=256, pad_to_max=True, use_checkpoint=True),
    train_cfg=dict(assigner=dict(type='ATSSAssigner', topk=9,
                                 iou_calculator=dict(type='BboxOverlaps2D_GLIP')),
                   allowed_border=-1, pos_weight=-1, debug=False),
    test_cfg=dict(nms_pre=1000, min_bbox_size=0, score_thr=0.0,
                  nms=dict(type='nms', iou_threshold=0.6), max_per_img=100))

# Identical runtime defaults to the Large supervised baseline. Training schedule
# and optimizer values are supplied by the same train_glip_rgbt.py entry point.
env_cfg = dict(cudnn_benchmark=False,
               mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
visualizer = dict(type='DetLocalVisualizer', vis_backends=[])
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=20),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2,
                    save_best='Acc@0.5', rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'))
randomness = dict(seed=42, deterministic=False)
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=24, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
load_from = None
resume = False

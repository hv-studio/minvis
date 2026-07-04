# Copyright (c) 2021-2022, NVIDIA Corporation & Affiliates. All rights reserved.
#
# This file contains MinVIS/CTVIS-family configuration code. MinVIS-
# derived portions are made available under the NVIDIA Source Code License-NC:
# https://github.com/NVlabs/MinVIS/blob/main/LICENSE
#
# This source is retained for internal compatibility only and must be
# excluded from commercial MDSTL artifacts unless separately authorized.

from detectron2.config import CfgNode

CN = CfgNode


def add_minvis_config(cfg: CfgNode) -> None:
    cfg.INPUT.SAMPLING_FRAME_RATIO = 1.0
    cfg.MODEL.MASK_FORMER.TEST.WINDOW_INFERENCE = False
    cfg.MODEL.MASK_FORMER.TEST.WINDOW_SIZE = -1
    cfg.MODEL.MASK_FORMER.REID_BRANCH = True


def add_ctvis_config(cfg: CfgNode) -> None:
    cfg.INPUT.REVERSE_AGU = False

    # Pseudo Data Use
    cfg.INPUT.PSEUDO = CN()
    cfg.INPUT.PSEUDO.AUGMENTATIONS = ['rotation']
    cfg.INPUT.PSEUDO.MIN_SIZE_TRAIN = (480, 512, 544, 576, 608, 640, 672, 704, 736, 768)
    cfg.INPUT.PSEUDO.MAX_SIZE_TRAIN = 768
    cfg.INPUT.PSEUDO.MIN_SIZE_TRAIN_SAMPLING = "choice_by_clip"
    cfg.INPUT.PSEUDO.CROP = CN()
    cfg.INPUT.PSEUDO.CROP.ENABLED = False
    cfg.INPUT.PSEUDO.CROP.TYPE = "absolute_range"
    cfg.INPUT.PSEUDO.CROP.SIZE = (384, 600)

    # LSJ
    cfg.INPUT.LSJ_AUG = CN()
    cfg.INPUT.LSJ_AUG.ENABLED = False
    cfg.INPUT.LSJ_AUG.IMAGE_SIZE = 1024
    cfg.INPUT.LSJ_AUG.MIN_SCALE = 0.1
    cfg.INPUT.LSJ_AUG.MAX_SCALE = 2.0

    # contrastive learning plugin
    cfg.MODEL.CL_PLUGIN = CN()
    cfg.MODEL.CL_PLUGIN.CL_PLUGIN_NAME = "CTCLPlugin"
    cfg.MODEL.CL_PLUGIN.REID_WEIGHT = 2.
    cfg.MODEL.CL_PLUGIN.AUX_REID_WEIGHT = 3.
    cfg.MODEL.CL_PLUGIN.NUM_NEGATIVES = 99
    cfg.MODEL.CL_PLUGIN.FUSION_LOSS = False
    cfg.MODEL.CL_PLUGIN.BIO_CL = False
    cfg.MODEL.CL_PLUGIN.ONE_DIRECTION = True
    cfg.MODEL.CL_PLUGIN.MOMENTUM_EMBED = True
    cfg.MODEL.CL_PLUGIN.NOISE_EMBED = False

    cfg.MODEL.MASK_FORMER.TEST.WINDOW_SIZE = 3
    cfg.MODEL.MASK_FORMER.TEST.TASK = 'vis'
    cfg.MODEL.MASK_FORMER.TEST.MAX_NUM = 20
    cfg.MODEL.MASK_FORMER.REID_HIDDEN_DIM = 256
    cfg.MODEL.MASK_FORMER.NUM_REID_HEAD_LAYERS = 3

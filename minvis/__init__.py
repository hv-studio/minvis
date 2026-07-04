# Copyright (c) 2021-2022, NVIDIA Corporation & Affiliates. All rights reserved.
#
# This package contains code derived from NVlabs/MinVIS, made available
# under the NVIDIA Source Code License-NC:
# https://github.com/NVlabs/MinVIS/blob/main/LICENSE
#
# MinVIS-derived code is retained in source for internal compatibility
# only and must be excluded from commercial MDSTL artifacts unless
# separately authorized.

"""
MinVIS & CTVIS Implementation.
"""

from .config import add_minvis_config, add_ctvis_config
from .minvis import MinVIS
from .ctvis import CTMinVIS, CTCLPlugin
from .video_mask2former_transformer_decoder import VideoMultiScaleMaskedTransformerDecoderMinVIS

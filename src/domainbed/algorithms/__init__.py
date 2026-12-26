from .algorithms import ARM as ARM
from .algorithms import CDANN as CDANN
from .algorithms import CORAL as CORAL
from .algorithms import DANN as DANN
from .algorithms import ERM as ERM
from .algorithms import ERM_GGA as ERM_GGA
from .algorithms import GGA_L as GGA_L
from .algorithms import GSAM as GSAM
from .algorithms import IRM as IRM
from .algorithms import MLDG as MLDG
from .algorithms import MMD as MMD
from .algorithms import MTL as MTL
from .algorithms import RSC as RSC
from .algorithms import SAGM as SAGM
from .algorithms import SAGM_DG as SAGM_DG
from .algorithms import SAM as SAM
from .algorithms import AbstractDANN as AbstractDANN
from .algorithms import AbstractMMD as AbstractMMD
from .algorithms import Algorithm as Algorithm
from .algorithms import ANDMask as ANDMask
from .algorithms import CutMix as CutMix
from .algorithms import F as F
from .algorithms import Fish as Fish
from .algorithms import GroupDRO as GroupDRO
from .algorithms import LinearScheduler as LinearScheduler
from .algorithms import Mixstyle as Mixstyle
from .algorithms import Mixstyle2 as Mixstyle2
from .algorithms import Mixup as Mixup
from .algorithms import OrgMixup as OrgMixup
from .algorithms import ParamDict as ParamDict
from .algorithms import SagNet as SagNet
from .algorithms import SelfReg as SelfReg
from .algorithms import VREx as VREx
from .algorithms import autograd as autograd
from .algorithms import copy as copy
from .algorithms import flat_grad as flat_grad
from .algorithms import get_optimizer as get_optimizer
from .algorithms import gsam as gsam
from .algorithms import itertools as itertools
from .algorithms import networks as networks
from .algorithms import nn as nn
from .algorithms import np as np
from .algorithms import random_pairs_of_minibatches as random_pairs_of_minibatches
from .algorithms import (
    resnet18_mixstyle2_L234_p0d5_a0d1 as resnet18_mixstyle2_L234_p0d5_a0d1,
)
from .algorithms import (
    resnet18_mixstyle_L234_p0d5_a0d1 as resnet18_mixstyle_L234_p0d5_a0d1,
)
from .algorithms import (
    resnet50_mixstyle2_L234_p0d5_a0d1 as resnet50_mixstyle2_L234_p0d5_a0d1,
)
from .algorithms import (
    resnet50_mixstyle_L234_p0d5_a0d1 as resnet50_mixstyle_L234_p0d5_a0d1,
)
from .algorithms import split_meta_train_test as split_meta_train_test
from .algorithms import to_minibatch as to_minibatch
from .algorithms import torch as torch


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError(f"Algorithm not found: {algorithm_name}")
    return globals()[algorithm_name]

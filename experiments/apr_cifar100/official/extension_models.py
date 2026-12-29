"""APR dataset and backbone variants for the paired CIFAR experiments."""

from pathlib import Path

import numpy as np
import torch
from libs.datasets.build import build_dataset
from libs.datasets.icifar100 import iCIFAR100
from libs.nets.backbones.cifar_resnet import CifarResNet
from libs.nets.build_net import build_net
from libs.nets.cos_net import SplitCosNet
from libs.utils.misc import seed_everything
from torchvision.datasets import CIFAR10

from .vit import make_vit


class _CIFAR10(iCIFAR100):
    """Reuse APR's train, APR and ADC transforms, replacing only the data source."""

    def __init__(self, cfg, logger, clsseed, root):
        # The upstream initializer always loads CIFAR-100 from its working directory.
        self.cfg = cfg
        self.logger = logger
        self.as_paths = False
        self.means = (0.4914, 0.4822, 0.4465)
        self.stds = (0.2470, 0.2435, 0.2616)
        self.num_classes = 10
        self.class_order = np.random.RandomState(clsseed).permutation(self.num_classes).tolist()
        train = CIFAR10(root, train=True, download=False)
        test = CIFAR10(root, train=False, download=False)
        self.train_data, self.test_data = train.data, test.data
        self.train_targets = self._map_cls(np.asarray(train.targets))
        self.test_targets = self._map_cls(np.asarray(test.targets))
        for labels, per_class in ((self.train_targets, 5000), (self.test_targets, 1000)):
            if not np.all(np.bincount(labels, minlength=self.num_classes) == per_class):
                raise ValueError("unexpected CIFAR-10 class counts")
        logger.info(f"CIFAR-10 class order = {self.class_order}")


def make_dataset(cfg, logger, seed, dataset, data_root):
    """Use the same class-order seed as APR. Task sizes come from cfg.incremental."""
    clsseed = seed + 1993
    if dataset in ("cifar100", "tinyimagenet"):
        return build_dataset(cfg, logger=logger, clsseed=clsseed)
    if dataset == "cifar10":
        return _CIFAR10(cfg, logger, clsseed, Path(data_root).expanduser())
    raise ValueError(f"unsupported dataset: {dataset}")


class _ViTFeatures(torch.nn.Module):
    """Expose the final normalized class token through APR's backbone interface."""

    def __init__(self):
        super().__init__()
        self.vit = make_vit()
        self.vit.heads = torch.nn.Identity()
        self.out_dim = self.vit.hidden_dim

    def forward(self, x):
        # APR caches batches of features. Release the other 64 tokens per image.
        return {"features": self.vit(x).contiguous()}


def make_net(cfg, backbone, seed):
    """Return a seeded SplitCosNet before the first task creates its cosine head."""
    seed_everything(seed)
    if backbone == "resnet18":
        return build_net(cfg)
    if backbone not in ("resnet34", "vit"):
        raise ValueError(f"unsupported backbone: {backbone}")

    # The upstream factory only knows resnet18. Build its empty SplitCosNet
    # wrapper on meta so the discarded extractor consumes no RNG draws or storage.
    with torch.device("meta"):
        model = SplitCosNet("resnet18", for_insubset=cfg.net.for_insubset)
    if backbone == "vit":
        model.net = _ViTFeatures()
        return model
    model.net = CifarResNet(
        inplanes=64,
        num_blocks_list=[3, 4, 6, 3],
        ch_list=[64, 128, 256, 512],
        stride_list=[1, 2, 2, 2],
        for_insubset=cfg.net.for_insubset,
    )
    return model

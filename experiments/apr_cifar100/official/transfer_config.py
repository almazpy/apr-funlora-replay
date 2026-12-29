"""Policies fixed before fitting the additional classifiers."""

import torch

from . import reproduce as runner

SPLITS = {"cifar10": (2, 5, 50000), "cifar100": (10, 10, 50000), "tinyimagenet": (20, 10, 100000)}


def options(dataset, backbone):
    cfg = runner.config("tinyimagenet" if dataset == "tinyimagenet" else "cifar100")
    width, tasks, total = SPLITS[dataset]
    cfg.incremental.init_cls = width
    cfg.incremental.increment = width
    if backbone == "vit":
        cfg.net.backbone_type = "vit"
        for optimizer, lr in ((cfg.init_optimizer, 3e-4), (cfg.incremental_optimizer, 1e-4)):
            optimizer.type = "adamw"
            optimizer.weight_decay = 0.05
            optimizer.lr = lr
    return cfg, width, tasks, total


def learner(cls, backbone):
    if backbone != "vit":
        return cls

    class VisionTransformerAPR(cls):
        def _configure_optimizer(self, optimizer_cfg, scheduler_cfg):
            if optimizer_cfg.type != "adamw" or scheduler_cfg.type != "cos":
                raise ValueError("unexpected optimizer for ViT")
            opt = torch.optim.AdamW(
                self._net.parameters(),
                lr=optimizer_cfg.lr,
                weight_decay=optimizer_cfg.weight_decay,
            )
            warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=5)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=scheduler_cfg.total_epochs - 5
            )
            return opt, torch.optim.lr_scheduler.SequentialLR(opt, [warmup, decay], [5])

    return VisionTransformerAPR

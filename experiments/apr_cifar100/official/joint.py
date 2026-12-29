"""T10 offline joint reference from the APR initial-task training recipe.

Run in the pinned APR checkout. This is a local control, not the authors'
unreleased per-seed Joint runs. There are no incremental stages in this control.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from libs.datasets.build import build_dataset
from libs.learners.apr import APR
from libs.nets.build_net import build_net
from libs.utils.logger import build_logger
from libs.utils.misc import seed_everything

from .reproduce import COMMIT, SEEDS, check_repo, config, digest, write_atomic


def train_joint(seed, out, logger, *, dataset="cifar100", backbone="resnet18", data_root=None):
    from .transfer_config import learner, options

    original = dataset == "cifar100" and backbone == "resnet18"
    if original:
        cfg, classes, total = config(), 100, 50000
    else:
        cfg, width, tasks, total = options(dataset, backbone)
        classes = width * tasks
    cfg.incremental.init_cls = classes
    cfg.log.interval = 1
    if original:
        data = build_dataset(cfg, logger=logger, clsseed=seed + 1993)
        seed_everything(seed)
        net = build_net(cfg)
    else:
        from .extension_models import make_dataset, make_net

        data = make_dataset(cfg, logger, seed, dataset, data_root)
        net = make_net(cfg, backbone, seed)
    order = np.random.RandomState(seed + 1993).permutation(classes).tolist()
    if data.class_order != order:
        raise ValueError("class order mismatch")
    model = learner(APR, backbone)(cfg, net, data, logger, None, "cuda")
    model._before_task(new_classes=classes, task_idx=0)
    loader = model._prepare_dataloader(new_classes=classes, task_idx=0, mode="train")
    if (len(loader.dataset), len(loader), loader.batch_size) != (total, (total + 63) // 64, 64):
        raise ValueError("expected the full training split")
    model.n_grad_accums = cfg.init_optimizer.grad_accum
    logger.info(f"Offline joint training, seed {seed}, {classes} classes, 200 epochs")
    started = time.monotonic()
    model._train_task(loader, cfg.init_optimizer, cfg.init_scheduler, task_idx=0)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    # Only the trained readout is needed. Skip class-statistic extraction.
    model._known_classes = model._cur_total_classes
    test = model._prepare_dataloader(new_classes=0, task_idx=0, mode="test")
    predictions, labels, _ = model._inference(test)
    labels = labels.flatten().long()
    predictions = predictions.flatten().long()
    if not torch.equal(torch.bincount(labels).cpu(), torch.full((classes,), 10000 // classes)):
        raise ValueError("unbalanced held-out examples")
    if predictions.shape != labels.shape or predictions.min() < 0 or predictions.max() >= classes:
        raise ValueError("invalid joint predictions")
    hits = torch.bincount(labels[predictions == labels], minlength=classes).cpu().tolist()
    checkpoint = out / f"seed{seed}.pt"
    temp = checkpoint.with_suffix(".part")
    torch.save({"order": order, "seed": seed, "encoder": model._net.state_dict()}, temp)
    temp.replace(checkpoint)
    result = {
        "seed": seed,
        "class_seed": seed + 1993,
        "order": order,
        "commit": COMMIT,
        "epochs": cfg.init_scheduler.total_epochs,
        "batch_size": loader.batch_size,
        "updates": len(loader) * cfg.init_scheduler.total_epochs,
        "train": len(loader.dataset),
        "test": len(test.dataset),
        "head": "Linear",
        "hits": hits,
        "correct": sum(hits),
        "sha256": digest(checkpoint),
        "seconds": elapsed,
    }
    if dataset != "cifar100" or backbone != "resnet18":
        result.update(dataset=dataset, backbone=backbone)
    write_atomic(checkpoint.with_suffix(".json"), json.dumps(result, allow_nan=False))
    logger.info(f"Completed seed {seed}, final accuracy {sum(hits) / 100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    check_repo()
    args.out.mkdir(parents=True, exist_ok=True)
    logger = build_logger("CL", str(args.out / "train.log"))
    for seed in args.seeds:
        path = args.out / f"seed{seed}.json"
        if path.exists():
            done = json.loads(path.read_text())
            if (
                done["seed"] != seed
                or done["commit"] != COMMIT
                or done["sha256"] != digest(path.with_suffix(".pt"))
            ):
                raise ValueError(f"invalid previous result {path}")
            continue
        train_joint(seed, args.out, logger)


if __name__ == "__main__":
    main()

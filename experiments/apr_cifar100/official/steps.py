"""GPU scheduling for APR. The network, optimizer, dataset and metrics are upstream."""

from __future__ import annotations

import math
import time

import torch
from libs.learners.apr import APR
from torch.nn import functional as F
from torch.utils.data import DataLoader


def noise_radius(protos):
    # Identical summation order and device to APR._add_proto_noise.
    return torch.sqrt(
        sum([torch.trace(p["cov"]) / p["cov"].shape[0] for p in protos]) / len(protos)
    )


def perturb(old, x, target, loops):
    for _ in range(loops):
        x = x.detach().requires_grad_(True)
        z = old(x)["features"]
        loss = F.mse_loss(z, target)
        (g,) = torch.autograd.grad(loss, x)
        x = x - (64 * g / torch.norm(g, keepdim=True))
    return x.detach(), F.pairwise_distance(z.detach(), target).sum()


def four_steps(old, x, target):
    return perturb(old, x, target, 4)


class Step:
    """Run exactly one real SGD batch per replay. SGD and scheduler stay in eager mode."""

    def __init__(self, model, params):
        self.model = model
        self.loops = model._cfg.apr.loops
        self.params = params
        self.k = model._known_classes
        self.old = model._old_net
        self.net = model._net
        self.mu = torch.stack([p["proto"] for p in model._prototypes])
        self.radius = noise_radius(model._prototypes)
        self.graph = None

    def core(self, real, y, px, py, noise):
        targets = self.mu[py] + 1.0 * (noise * self.radius)
        pseudo, dist = perturb(self.old, px, targets, self.loops)
        x = torch.cat([real, pseudo], 0)
        with torch.no_grad():
            old_logits = self.old(x)["logits"]
        output = self.net(x)
        logits = output["logits"]
        # The mask y>=K in APR._loss is true for precisely the leading n rows.
        n = len(real)
        ce = F.cross_entropy(logits[:n, self.k :].contiguous(), y - self.k)
        kd = 10.0 * self.model._kd_loss(logits[:, : self.k], old_logits)
        (ce + kd).backward()
        # Use the same four loss columns as the synthetic replay trials.
        return torch.stack((ce.detach(), kd.detach(), ce.new_zeros(()), dist)), pseudo

    def __call__(self, inputs, capture=True):
        if not capture:
            for p in self.params:
                p.grad = None
            return self.core(*inputs)
        if self.graph is None:
            self.inputs = [torch.empty_like(x) for x in inputs]
            for buf, x in zip(self.inputs, inputs, strict=True):
                buf.copy_(x)
            for p in self.params:
                p.grad = None
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.core(*self.inputs)
            self.grads = [p.grad for p in self.params]
        else:
            for buf, x in zip(self.inputs, inputs, strict=True):
                buf.copy_(x, non_blocking=True)
            if self.params[0].grad is not self.grads[0]:
                for p, g in zip(self.params, self.grads, strict=True):
                    p.grad = g
        # Capturing records the operations. Only replay launches the CUDA work.
        self.graph.replay()
        return self.out


def validate_cfg(cfg):
    tiny = cfg.data.type == "TinyImageNet"
    assert (
        cfg.apr.p_batchsize,
        cfg.apr.loops,
        cfg.apr.perturb_alpha,
        cfg.apr.proto_noise_mag,
    ) == (64, 6 if tiny else 4, 64, 1)
    assert cfg.apr.do_reproducible_trans and cfg.apr.perturb and not cfg.apr.clamp_x
    assert (cfg.data.train.batch_size, cfg.loss.cls_lambda, cfg.loss.kd_lambda) == (
        64 if tiny else 32,
        1,
        10,
    )
    assert cfg.incremental_optimizer.grad_accum == 1 and not cfg.learner.amp


def ordered_pool(dataset):
    # The parameters were already fixed by APR. This cache is BEFORE the
    # per-minibatch perturbation. A dedicated generator preserves upstream RNG.
    g = torch.Generator().manual_seed(461)
    stream = DataLoader(dataset, batch_size=128, num_workers=2, shuffle=False, generator=g)
    src = torch.cat([x for x, _, _ in stream])
    return src.cuda()


def index_stream(length):
    while True:
        # Same RandomSampler, base seed and drop_last as the APR worker loader.
        yield from DataLoader(range(length), 64, shuffle=True, num_workers=0, drop_last=True)


class ScheduledAPR(APR):
    """Same data pipeline, optimization schedule and evaluation in both APR arms."""

    idle = 0.0
    capture = True
    step_class = Step
    train_examples = 5000

    def extra_batch(self, size):
        return ()

    def _train_task(self, train_dataloader, optimizer_cfg, scheduler_cfg, task_idx):
        # T1 is always restored from the matching APR reference checkpoint.
        validate_cfg(self._cfg)
        batches = math.ceil(self.train_examples / self._cfg.data.train.batch_size)
        if (
            task_idx < 1
            or len(train_dataloader) != batches
            or len(train_dataloader.dataset) != self.train_examples
            or scheduler_cfg.total_epochs != 100
        ):
            raise ValueError("expected an official incremental task")
        optimizer, scheduler = self._configure_optimizer(optimizer_cfg, scheduler_cfg)
        self._net.train()
        step = self.step_class(self, list(self._net.parameters()))
        # Match both DataLoader iterator initializations and the CPU noise
        # draws in the reference, including the first pass before source caching.
        self.iter_p_dataloader = iter(self.p_dataloader)
        cache = ordered_pool(self.p_dataloader.dataset)
        if len(cache) != 200 * self._known_classes:
            raise ValueError("invalid APR candidate pool")
        indices = index_stream(len(cache))
        self.history = []
        self.updates = 0
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        start = time.monotonic()
        with torch.cuda.stream(stream):
            for epoch in range(1, scheduler_cfg.total_epochs + 1):
                totals = torch.zeros(4, device="cuda")
                for real, y, _ in train_dataloader:
                    if self.iter_p_dataloader is not None:
                        try:
                            px, py, _ = next(self.iter_p_dataloader)
                            px, py = px.cuda(non_blocking=True), py.cuda(non_blocking=True)
                        except StopIteration:
                            self.iter_p_dataloader = None
                    if self.iter_p_dataloader is None:
                        ids = next(indices).cuda(non_blocking=True)
                        px, py = cache[ids], ids // 200
                    noise = torch.normal(0, 1, size=(64, step.mu.shape[1]))
                    batch = [
                        real.cuda(non_blocking=True),
                        y.cuda(non_blocking=True),
                        px,
                        py,
                        noise.cuda(non_blocking=True),
                        *self.extra_batch(len(y)),
                    ]
                    capture = (
                        self.capture
                        and self.updates >= 3
                        and len(y) == self._cfg.data.train.batch_size
                    )
                    metrics, _ = step(batch, capture=capture)
                    optimizer.step()
                    totals.add_(metrics)
                    self.updates += 1
                    if self.idle:
                        stream.synchronize()
                        time.sleep(self.idle)
                scheduler.step()
                row = (totals / len(train_dataloader)).tolist()
                if not all(math.isfinite(v) for v in row):
                    raise FloatingPointError("nonfinite APR metrics")
                self.history.append(row)
                if epoch in (1, 2, 5) or epoch % 10 == 0:
                    self._logger.info(
                        "T%d epoch %d/100 CE %.5f KD %.5f replay CE %.5f elapsed %.1fs",
                        task_idx + 1,
                        epoch,
                        *row[:3],
                        time.monotonic() - start,
                    )
        stream.synchronize()
        optimizer.zero_grad(set_to_none=True)
        self.iter_p_dataloader = self.p_dataloader = None
        self._net.eval()
        if self.updates != batches * scheduler_cfg.total_epochs:
            raise ValueError("unmatched update count")

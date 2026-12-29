# Transfer experiment protocols

The original analysis uses Split CIFAR-100 and ResNet-18 with seeds 0, 1000 and 2000. The trained cosine head was selected after examining the first benchmark. The two tests below use that readout by design. Their scores stay separate from the original three runs.

## Comparisons fixed before training

| Dataset | Classifier | Tasks | Seed | What changes |
|---|---|---|---:|---|
| Tiny ImageNet | ResNet-18 | 10 groups of 20 | 0 | New labels and images, adapted generator, Tiny ImageNet APR settings |
| CIFAR-100 | ViT | 10 groups of 10 | 0 | Classifier and optimization, keeping the exact CIFAR-100 seed 0 generator and images |

The main outcome is final accuracy on the 10,000 labeled validation or test examples with one prediction among all 200 or 100 classes. The prespecified contrast is the APR model with labeled generated replay and a trained cosine head versus a fresh classifier trained on the same generated pool. Also compare against plain APR with Mahalanobis and cosine readouts. Report all three APR readouts including NCM under both training conditions. The joint reference sees the whole training set. A single seed can expose a failure to transfer. It cannot estimate variability across orders. These two tests leave the interaction between architecture and dataset open.

Every model starts from random weights. Class order is the permutation from NumPy RandomState with seed 1993 plus the experiment seed. Both incremental classifiers start at identical T1 weights and statistics. Both use eager execution at later tasks, with the same real examples, four or six perturbation steps and the same distillation target construction. Generated replay contributes one labeled draw per real example starting at T2. Only the acquisition checkpoints and generated labels for classes seen so far are available. The fresh control trains once at the last task on all 500,000 generated images, for 30 epochs of 5,000 updates. No incremental prediction uses a task identifier.

## Reproduction

Follow the environment setup in [REPRODUCE.md](REPRODUCE.md). The Tiny ImageNet experiment uses the original 200-class archive with SHA-256
`6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821`.
Provide the extracted `tiny-imagenet-200/train` and `tiny-imagenet-200/val` under the APR checkout's `data` folder. Keep the original validation layout with images and val_annotations.txt. The unlabeled test set is unused. The order of class names follows ImageFolder. CIFAR-100 uses the same raw data and the verified RK4 acquisition cache from the main run. Keep train.json and the ten generator snapshots in its parent folder for the audit.

```bash
# Execute from the repository root with the training environment activated.
export APR_ROOT="$PWD/external/APR-EFCIL"
export FUN_ROOT="$PWD/external/funlora"
export CIFAR_DATA="$APR_ROOT/data"
export C100_POOL="$PWD/artifacts/fun_s0/rk4"
bash experiments/dual_apr/run_transfer.sh tinyimagenet 0
bash experiments/dual_apr/run_transfer.sh vit 0
```

The default allocation uses 64 SMs. Set FUN_SMS=0 for GPUs without CUDA green context support. Each run obtains a lock in its own folder under `artifacts/transfer/`. Run the same command to resume from verified checkpoints. The joint model and initial APR task restart from the beginning if interrupted mid-training. The audit checks class order, generator updates and changed weights, image hashes, initial and per-task snapshots, prediction counts, the optimizer update budget and the identity of the pixel pool. Inspect `checked/rng.csv` for divergence in the CPU and GPU RNG states after each task. The final accuracy table is `checked/scores.csv`. Keep any mismatch visible when reporting.

## Tiny ImageNet

We use the [APR Tiny ImageNet configuration](https://github.com/hirotomusiker/APR-EFCIL/blob/32053f6b56c36b5b3588b5bab0ce12c2638a55f5/configs/tinyimagenet/apr.yaml). Each task has 10,000 real images and 1,000 labeled validation images. Classifier training uses random 32-pixel crops with padding 4 and horizontal flips. Evaluation takes a central 56-pixel crop from each 64-pixel image. APR uses ImageNet normalization. The fresh classifier retains the FunLoRA range of [−1, 1]. Both APR conditions run 31,400 initial updates and 15,700 per subsequent task, for 172,700 total. Each incremental update uses up to 64 real images and 64 APR perturbations with six steps. The replay arm draws nine million extra images in total. Joint uses 100,000 training images for 200 epochs, or 312,600 updates.

FunLoRA has no Tiny ImageNet preset in the pinned checkout. We adapt its 64-pixel [ImageNet-100 configuration](https://github.com/vic-ene/funlora/blob/bb15792d6445fc971d56a6d9c78153e1f16b2ff2/___configs/imagenet100_blurred_64_incremental.yaml) for 200 classes. We keep the public model builder's width 128, two residual blocks, multipliers [1, 2, 3, 4] and attention at 32, 16 and 8 pixels. There are 92,109,031 parameters. No checkpoint is loaded from a different dataset. The first 20 classes train jointly for 250 epochs. After T1 the shared parameters are frozen. Each subsequent class gets 200 epochs. Adam uses learning rates 0.0001 then 0.01 and 300 warmup steps per stage. The minibatch has up to 128 examples. Gradients are accumulated over chunks of 32 weighted by the number of images, before clipping, Adam, learning rate and EMA updates. The generator takes 19,750 + 180 × 800 = 163,750 updates. Each class contributes 2,500 images from 50 batches of 50, using five RK4 integration steps and 20 network evaluations per batch. The uint8 cache takes 5.72 GiB for pixels.

## CIFAR-100 ViT

The classifier has 4-pixel patches, six encoder layers, six heads, 384 hidden features and a feed-forward width of 1,536. It uses the normalized class token, no dropout and no pretraining. It has 10,730,113 parameters with the final cosine head and 10,730,212 with a linear classifier. APR and Joint use AdamW with weight decay 0.05. The initial and joint peak learning rate is 0.0003. Incremental tasks use 0.0001. Each stage starts at one tenth of its peak, warms up for five epochs and then follows cosine decay. The fresh classifier uses AdamW with the same weight decay and a one-cycle learning rate with peak 0.0003, ten percent warmup and fixed momentum coefficients. Classifier update counts and crops match the CIFAR-100 main protocol. The results measure transfer to this ViT training recipe, including the optimizer change.

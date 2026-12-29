# Reproducing the Split CIFAR-100 experiments

Run the commands below in Bash from the project root. This repository supplies the training drivers, the APR-only baseline, the six FunLoRA conditions and the reporting code. The only source checkouts needed are the two public author repositories below. All weights are learned from CIFAR-100. The shared T1 checkpoint is an output of the first stage.

## Environment and data

The measured runs used Linux, CPython 3.12, a GeForce RTX 5090, PyTorch 2.10.0 with CUDA 12.8, and torchvision 0.25.0. Use one visible CUDA GPU per run. Allow about 25 GiB of free disk for the three sets of artifacts, plus space for the sources, dataset and Python environment. The measured setup used a large open-file limit. If DataLoader workers run out of file descriptors, check `ulimit -Sn` and `ulimit -Hn` and increase the soft limit within the available hard limit. One host used 524288.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
mkdir -p external
git clone https://github.com/hirotomusiker/APR-EFCIL.git external/APR-EFCIL
git -C external/APR-EFCIL checkout --detach 32053f6b56c36b5b3588b5bab0ce12c2638a55f5
git clone https://github.com/vic-ene/funlora.git external/funlora
git -C external/funlora checkout --detach bb15792d6445fc971d56a6d9c78153e1f16b2ff2
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

The CPU tests check class ordering, loss and gradient agreement with APR, acquisition and sampling invariants, classifier resume, counts and paired differences. Tests that import the authors' code skip when the corresponding checkout is absent. The experiment scripts check the source revisions and APR configuration. Use regular Python with assertions enabled.

APR's torchvision loader downloads the CIFAR-100 Python archive on first use. For an offline run, provision the extracted `cifar-100-python/{train,test,meta}` under `external/APR-EFCIL/data/` in advance. FunLoRA reads the same files and checks the train and test digests. Set `APR_ROOT` and `FUN_ROOT` to absolute paths to use existing clean checkouts. The [APR license](experiments/apr_cifar100/official/LICENSE-APR) accompanies the adapted runner. External sources and data remain under their respective terms.

## 1. Train T1 and the APR-only reference

```bash
bash experiments/apr_cifar100/official/run_apr.sh 0 1000 2000
```

The wrapper runs the following two modules from the author checkout so that its relative data and configuration paths work. For a single seed these commands are equivalent to `run_apr.sh 0`.

```bash
(
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  export OMP_NUM_THREADS=4
  ref="$PWD/artifacts/official_runs"
  cd external/APR-EFCIL
  python -m experiments.apr_cifar100.official.reproduce --root "$ref" --seeds 0
  python -m experiments.apr_cifar100.official.baseline --root "$ref" --seeds 0
)
```

The first module initializes the upstream CIFAR ResNet-18 and trains T1 from scratch. The second restores the T1 model, class statistics and RNG state, then trains T2 through T10. Leave `artifacts/official_runs/initial/seed*.pt`, `apr/seed*/T*.pt`, their JSON sidecars and `apr/seed*/metrics.json` in place. The replay runs share the T1 checkpoint. Later APR-only states are read for RNG comparisons after each task. `APR_REFERENCE` changes the reference directory used by both shell scripts.

## 2. Train FunLoRA and run the six conditions

```bash
for seed in 0 1000 2000
do
  bash experiments/dual_apr/run_fun.sh "$seed"
done
```

The wrapper runs `fun_official` once for training and once per solver for sampling. It runs `fun_classifier` for the four synthetic-only conditions and `official_replay --eager` for the other two. Files and logs land in `artifacts/fun_s<seed>/`. The table counts classifier updates. Each generator separately takes 128,000 updates.

| Directory | Solver | Images per class in pool | Classifier protocol | Updates |
|---|---|---:|---|---:|
| `ordinary` | DOPRI5 | 500 | Fresh model at T10 | 15,000 |
| `repeat` | DOPRI5 | 500 | Same images, ten copies per epoch | 150,000 |
| `rk4_repeat` | RK4 | 500 | First 500 per class, ten copies per epoch | 150,000 |
| `resample` | RK4 | 5,000 | Fresh model at T10 | 150,000 |
| `apr_dopri5` | DOPRI5 | 500 | APR plus generated examples at T2–T10 | 157,100 |
| `apr_rk4` | RK4 | 5,000 | APR plus generated examples at T2–T10 | 157,100 |

The wrapper uses CUDA green contexts through `cuda.bindings` (12.9.4 in the CUDA wheel environment). The measured allocations were 48 SMs for seed 0 generator training, DOPRI5 sampling and the ordinary classifier, and 64 SMs for the subsequent FunLoRA jobs. Generator pacing was 10 ms, classifier pacing 6 ms except for 10 ms on seed 0 ordinary. On GPUs without green-context support use `FUN_SMS=0 bash experiments/dual_apr/run_fun.sh 0`, substituting each seed. This changes hardware scheduling. The APR-only reference uses its own schedule with CUDA graph capture, while APR with generated examples ran eagerly after graph capture stalled. Wall-clock times are unsuitable for comparing methods.

Rerun the same wrapper and arguments to resume. Checkpoints are saved every 25 epochs of generator T1, after each later class, after each sampled class, after each synthetic-only classifier epoch and after each APR task. Use a separate artifact directory for an independent repetition. The measured seed 2000 generator training completed on one host. After a host interruption, DOPRI5 resumed on another RTX 5090 from the 94 verified classes (arrival labels 0–93). Sampling consumes the skipped noise draws and checks the saved files. Bitwise equivalence across hosts has not been established.

## 3. Offline joint control

```bash
bash experiments/apr_cifar100/official/run_joint.sh 0 1000 2000
```

This independent control trains on all 50,000 real training images at once. It uses the pinned APR CIFAR ResNet-18, its trained cosine head, and the upstream initial training loop. We set the initial class count to 100 and print one line per epoch. We use the same three seeds and the same class permutations as the incremental runs. These permutations fix the class mapping without restricting the joint training set. We compute only the final test score, so no class-statistic estimation is needed.

The optimizer is SGD with momentum 0.9, initial learning rate 0.1 with cosine decay, weight decay 0.0005, batch size 64 including the last partial batch, and 200 epochs. This gives 156,400 updates on all classes. The wrapper uses 64 SMs. On machines without CUDA green contexts, run the module from the upstream checkout without the `experiments.dual_apr.limited 64` prefix. The wrapper skips seeds already recorded with a matching checkpoint checksum. Interrupted seeds must be retrained. This is a local T10 control. The paper's Joint figure of 78.69% is used only for context.

## 4. Audit and aggregate

```bash
export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES='' python -m experiments.dual_apr.fun_audit \
  --source artifacts --out artifacts/report --seeds 0 1000 2000
CUDA_VISIBLE_DEVICES='' python -m experiments.dual_apr.fun_report \
  --source artifacts --out artifacts/report --seeds 0 1000 2000 \
  --reference "${APR_REFERENCE:-$PWD/artifacts/official_runs}"
# Run after the three offline controls and their paired comparisons are complete.
python scripts/export_joint.py --source artifacts/joint --results artifacts/report
```

The outputs are separate from the measured [results](results/). For a single run pass `--seeds 0` to both commands. The generator audit requires all requested solver pools. It checks each acquired checkpoint, changed rows and every sampled file's SHA-256. The classifier report can run mid-experiment. It emits only complete trials and uses the intersection of completed seeds for each paired difference.

| Output | Full three-seed check, excluding headers |
|---|---|
| `joint.csv` | 3 offline controls including all ten class-group counts and paired differences |
| `generator.csv` | 30 task snapshots |
| `samples.csv` | 600 class files across the two solvers |
| `status.csv` | 18 complete conditions |
| `replay.csv` | 54 incremental tasks, with RNG and checkpoint diagnostics |
| `tasks.csv` | 282 rows including the reference, all APR readouts and the four T10 classifiers |
| `summary.csv` | 37 rows, each with `n=3`, mean and sample standard deviation |

Accuracy uses the number correct over 1,000 test examples per seen task. At T10 the denominator is 10,000. Paired differences are percentage points. The report leaves the standard deviation blank for one seed. Inspect both RNG columns in `replay.csv`. A mismatch is recorded and never overwritten to match the reference. Metadata and checkpoint digests can differ across reruns because timing information is serialized. Use the metrics and paired comparisons for replication.

## Protocol and scope

- The class order is `numpy.random.RandomState(seed + 1993).permutation(100)` in ten blocks of ten. Each learner consumes real training data from the current task only. The dataset loader holds the benchmark on the host. The method retains model parameters, old class statistics and generated images. Generation uses known class labels. At test time the classifier receives the image alone and considers all seen classes.
- [FunLoRA](https://github.com/vic-ene/funlora/tree/bb15792d6445fc971d56a6d9c78153e1f16b2ff2) supplies the U-Net, class-dependent layers, flow matcher and configuration. Our training loop learns the first ten classes jointly for 500 epochs, freezes shared weights, then trains each new class for 300 epochs. Both stages use the public YAML's 300 warmup steps. [The paper](https://arxiv.org/abs/2510.02631) describes 1,000 for the initial stage. Class order, random streams, device-side shuffling and flips, TF32 permission, channels-last generation, fused Adam and averaging only the updated rows after T1 can affect replication.
- Each class is generated from its acquisition-task checkpoint. The pipeline precomputes the pools and restricts replay at task `t` to the first `10t` labels. DOPRI5 uses absolute and relative tolerance 0.0001. RK4 uses a step size of 0.2, giving five intervals and 20 velocity evaluations per batch. The first 500 noise draws per class are shared across solvers. The other 4,500 use a separate stream seeded with `seed + 1000000`. Samples are quantized to uint8.
- Synthetic-only classifiers are new torchvision ResNet-18 models with a 3×3 stride-one stem, no max pool and 100 outputs. Only T10 is trained and evaluated. Training uses NCHW, batch size 100, random crops and flips, SGD with weight decay 0.0005 and 30 epochs of OneCycleLR with maximum learning rate 0.1 and inverse momentum cycling from 0.95 to 0.85 and back. The RK4 repetition control shares the label order and update budget of Resample.
- [APR](https://github.com/hirotomusiker/APR-EFCIL/tree/32053f6b56c36b5b3588b5bab0ce12c2638a55f5) supplies the dataset, network, optimizer, adversarial drift compensation and evaluation. Training uses 200 epochs at T1 and 100 thereafter, with 15,800 and 15,700 updates respectively. The incremental runner caches the current-task APR sources before their four perturbation steps. Replay adds one generated example per real example at T2–T10, 4.5 million draws total. Weight-one cross entropy over all seen labels augments the real new-class cross entropy and weight-ten distillation on real and APR-perturbed examples. The shared forward pass also changes BatchNorm statistics.
- APR's `Linear` is the trained split cosine head, evaluated by taking the largest score across all seen classes. The original primary readout was Mahalanobis. Comparing `Linear` across the two APR models isolates the change in training more closely than comparing different readouts. The trained head was highlighted after examining these results. The synthetic-only classifier uses a standard linear layer.

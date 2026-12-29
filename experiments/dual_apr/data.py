"""Split CIFAR-100, CIFAR-10 and Tiny ImageNet protocols."""

import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch

_SHA256 = {
    "train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
    "test": "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864",
}


def _load_split(root, split):
    path = Path(root).expanduser() / "cifar-100-python" / split
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256[split]:
        raise ValueError(f"Unexpected CIFAR-100 checksum for {path}")
    data = pickle.loads(raw, encoding="bytes")
    return data[b"data"].reshape(-1, 3, 32, 32), np.asarray(data[b"fine_labels"])


class CIFAR:
    """Host-side benchmark. Learners receive only independent task batches."""

    classes = 100
    increment = 10
    train_per_class = 500
    image_size = 32
    _read = staticmethod(_load_split)

    def __init__(self, root, seed=0, device="cuda"):
        self.device = device
        self.order = np.random.RandomState(seed + 1993).permutation(self.classes).tolist()
        ranks = np.argsort(self.order)
        self._images = {}
        for split in ("train", "test"):
            images, labels = self._read(root, split)
            indices = np.argsort(ranks[labels], kind="stable")
            self._images[split] = torch.from_numpy(images[indices]).view(
                self.classes, -1, 3, self.image_size, self.image_size
            )

    def _batch(self, task, split):
        tasks = self.classes // self.increment
        if not 1 <= task <= tasks:
            raise ValueError(f"task must be in 1..{tasks}")
        stop = task * self.increment
        start = stop - self.increment if split == "train" else 0
        return self._select(split, start, stop)

    def _select(self, split, start, stop):
        images = self._images[split][start:stop]
        labels = torch.arange(start, stop, device=self.device).repeat_interleave(images.size(1))
        return images.flatten(0, 1).to(self.device, torch.float32).div_(255), labels

    def train(self, task):
        return self._batch(task, "train")

    def test(self, task):
        return self._batch(task, "test")


_C10_SHA256 = {
    "data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
    "test_batch": "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
}


class CIFAR10(CIFAR):
    """Two new classes per task with labels remapped to arrival order."""

    classes = 10
    increment = 2
    train_per_class = 5000

    @staticmethod
    def _read(root, split):
        folder = Path(root).expanduser() / "cifar-10-batches-py"
        names = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
        images, labels = [], []
        for name in names:
            path = folder / name
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != _C10_SHA256[name]:
                raise ValueError(f"Unexpected CIFAR-10 checksum for {path}")
            data = pickle.loads(raw, encoding="bytes")
            images.append(data[b"data"].reshape(-1, 3, 32, 32))
            labels.extend(data[b"labels"])
        return np.concatenate(images), np.asarray(labels)


class TinyImageNet(CIFAR):
    """APR's class and file order, decoding only the requested RGB images."""

    classes = 200
    increment = 20
    train_per_class = 500
    test_per_class = 50
    image_size = 64

    def __init__(self, root, seed=0, device="cuda"):
        from torchvision.datasets import ImageFolder

        self.device = device
        self.order = np.random.RandomState(seed + 1993).permutation(self.classes).tolist()
        folder = Path(root).expanduser() / "tiny-imagenet-200"
        train = ImageFolder(folder / "train")
        if len(train.classes) != self.classes:
            raise ValueError("unexpected number of Tiny ImageNet classes")
        self._paths = {s: [[] for _ in self.order] for s in ("train", "test")}
        # Match APR's ImageFolder traversal and val_annotations.txt order.
        # Within each remapped class APR selects indices without reordering.
        for path, label in train.imgs:
            self._paths["train"][label].append(path)
        val = folder / "val"
        for line in (val / "val_annotations.txt").read_text().splitlines():
            filename, wnid, *_ = line.split("\t")
            label = train.class_to_idx[wnid]
            self._paths["test"][label].append(val / "images" / filename)
        for split, count in (("train", self.train_per_class), ("test", self.test_per_class)):
            if any(len(files) != count for files in self._paths[split]):
                raise ValueError(f"unexpected Tiny ImageNet {split} class counts")

    def _select(self, split, start, stop):
        from PIL import Image

        count = self.train_per_class if split == "train" else self.test_per_class
        size = self.image_size
        images = np.empty(((stop - start) * count, 3, size, size), dtype=np.uint8)
        for i, label in enumerate(self.order[start:stop]):
            for j, path in enumerate(self._paths[split][label]):
                with Image.open(path) as source:
                    if source.size != (size, size):
                        raise ValueError(f"unexpected Tiny ImageNet image dimensions in {path}")
                    images[i * count + j] = np.asarray(source.convert("RGB")).transpose(2, 0, 1)
        labels = torch.arange(start, stop, device=self.device).repeat_interleave(count)
        return torch.from_numpy(images).to(self.device, torch.float32).div_(255), labels

    def train_class(self, c):
        """A single arrival class for the generator after joint task 1."""
        if not 0 <= c < self.classes:
            raise ValueError("invalid Tiny ImageNet class")
        return self._select("train", c, c + 1)

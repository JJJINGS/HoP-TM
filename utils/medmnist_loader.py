import os
import zipfile
import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_MEDMNIST_DIRS = [
    "/home/ma-user/modelarts/user-job-dir/test/datasets/medmnist_224",
    os.path.expanduser("~/.medmnist"),
]

# Canonical metadata for the 4 MedMNIST v2 224x224 datasets
# Mean and std aligned with code.zip/data/dataset_statistics.py
MEDMNIST_224_SPECS = {
    "pathmnist": {
        "canonical_name": "PathMnist",
        "filename": "pathmnist_224.npz",
        "channel": 3,
        "im_size": (224, 224),
        "num_classes": 9,
        "mean": [0.708, 0.543, 0.651],
        "std": [0.095, 0.152, 0.118],
    },
    "bloodmnist": {
        "canonical_name": "BloodMnist",
        "filename": "bloodmnist_224.npz",
        "channel": 3,
        "im_size": (224, 224),
        "num_classes": 8,
        "mean": [0.524, 0.448, 0.538],
        "std": [0.231, 0.199, 0.221],
    },
    "octmnist": {
        "canonical_name": "OCTMnist",
        "filename": "octmnist_224.npz",
        "channel": 1,
        "im_size": (224, 224),
        "num_classes": 4,
        "mean": [0.492],
        "std": [0.235],
    },
    "organamnist": {
        "canonical_name": "OrganAMnist",
        "filename": "organamnist_224.npz",
        "channel": 1,
        "im_size": (224, 224),
        "num_classes": 11,
        "mean": [0.079],
        "std": [0.137],
    },
}


def _normalize_key(dataset_name):
    if not isinstance(dataset_name, str):
        return ""
    return dataset_name.strip().lower().replace("_224", "").replace("-", "")


def is_medmnist_224(dataset_name):
    return _normalize_key(dataset_name) in MEDMNIST_224_SPECS


def _resolve_npz_path(filename, data_path=None):
    candidates = []
    if data_path and data_path not in ("data_path", ""):
        candidates.append(os.path.join(data_path, filename))
        candidates.append(os.path.abspath(os.path.join(data_path, filename)))
    for d in DEFAULT_MEDMNIST_DIRS:
        candidates.append(os.path.join(d, filename))
    for path in candidates:
        if os.path.isfile(path):
            return os.path.realpath(path)
    raise FileNotFoundError(
        f"Could not find {filename}. Checked: {candidates}"
    )


def _ensure_unpacked_split(npz_path, split):
    """
    Unpack `<split>_images.npy` and `<split>_labels.npy` once next to the .npz file
    so subsequent runs load instantaneously via mmap without re-inflating multi-GB zip files.
    """
    npz_dir = os.path.dirname(npz_path)
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    cache_dir = os.path.join(npz_dir, "_unpacked", stem)
    img_npy = os.path.join(cache_dir, f"{split}_images.npy")
    lbl_npy = os.path.join(cache_dir, f"{split}_labels.npy")

    if os.path.isfile(img_npy) and os.path.isfile(lbl_npy):
        return img_npy, lbl_npy

    os.makedirs(cache_dir, exist_ok=True)
    print(f"[MedMNIST-224] First-time unpacking {stem} ({split}) for fast mmap loading...", flush=True)
    with zipfile.ZipFile(npz_path, "r") as zf:
        for member, target in ((f"{split}_images.npy", img_npy), (f"{split}_labels.npy", lbl_npy)):
            if os.path.isfile(target):
                continue
            tmp_path = target + f".tmp.{os.getpid()}"
            with zf.open(member, "r") as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            os.replace(tmp_path, target)
    return img_npy, lbl_npy


class NPZMedMNISTDataset(Dataset):
    def __init__(self, npz_path, split, mean, std, normalize=True):
        self.npz_path = npz_path
        self.split = split
        self.normalize = normalize
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        img_npy, lbl_npy = _ensure_unpacked_split(npz_path, split)
        self.images = np.load(img_npy, mmap_mode="r")
        self.labels = np.load(lbl_npy).reshape(-1).astype(np.int64)
        self._indices_by_class = None

    def __len__(self):
        return int(self.labels.shape[0])

    def _to_tensor(self, img_np):
        # Copy slice out of read-only mmap into writable tensor
        arr = np.array(img_np, copy=True)
        if arr.ndim == 2:
            t = torch.from_numpy(arr).unsqueeze(0).float().div_(255.0)
        else:
            t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        if self.normalize:
            t = (t - self.mean) / self.std
        return t

    def __getitem__(self, idx):
        return self._to_tensor(self.images[idx]), int(self.labels[idx])

    def sample_per_class(self, c, n):
        if self._indices_by_class is None:
            num_cls = int(self.labels.max()) + 1
            self._indices_by_class = [np.where(self.labels == k)[0] for k in range(num_cls)]
        pool = self._indices_by_class[c]
        chosen = np.random.permutation(pool)[:n]
        return torch.stack([self._to_tensor(self.images[int(i)]) for i in chosen], dim=0)


def load_medmnist_224_dataset(dataset_name, data_path=None, zca=False):
    key = _normalize_key(dataset_name)
    if key not in MEDMNIST_224_SPECS:
        raise ValueError(f"Unsupported MedMNIST-224 dataset: {dataset_name}")
    spec = MEDMNIST_224_SPECS[key]
    npz_path = _resolve_npz_path(spec["filename"], data_path=data_path)

    channel = spec["channel"]
    im_size = spec["im_size"]
    num_classes = spec["num_classes"]
    mean = spec["mean"]
    std = spec["std"]

    dst_train = NPZMedMNISTDataset(npz_path, "train", mean=mean, std=std, normalize=(not zca))
    dst_test = NPZMedMNISTDataset(npz_path, "test", mean=mean, std=std, normalize=(not zca))
    class_map = {x: x for x in range(num_classes)}
    return channel, im_size, num_classes, mean, std, dst_train, dst_test, class_map

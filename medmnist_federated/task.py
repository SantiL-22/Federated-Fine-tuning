"""medmnist_federated: Federated Fine-tuning of ResNet-18 on OrganAMNIST.

Dataset loading uses the official `medmnist` pip package (pip install medmnist)
which downloads directly from Zenodo — no HuggingFace dataset required.
The data is then wrapped into a Flower-compatible FederatedDataset manually.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomRotation,
    Resize,
    ToTensor,
)
from flwr_datasets.partitioner import (
    DirichletPartitioner,
    IidPartitioner,
    PathologicalPartitioner,
)

# ── Constants ─────────────────────────────────────────────────────────────────
NUM_CLASSES  = 11   # OrganAMNIST has 11 abdominal organ classes
DATASET_NAME = "organamnist"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Transforms ────────────────────────────────────────────────────────────────
train_tf = Compose([
    Resize((224, 224)),
    RandomHorizontalFlip(),
    RandomRotation(10),
    ToTensor(),
    Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_tf = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _to_rgb(tensor: torch.Tensor) -> torch.Tensor:
    """Repeat grayscale channel to produce a 3-channel tensor."""
    return tensor.repeat(3, 1, 1) if tensor.shape[0] == 1 else tensor


# ── Torch Dataset wrapper around medmnist ─────────────────────────────────────

class OrganAMNISTDataset(Dataset):
    """Wraps the medmnist OrganAMNIST split into a standard PyTorch Dataset."""

    def __init__(self, split: str = "train", transform=None):
        import medmnist
        from medmnist import INFO

        info       = INFO[DATASET_NAME]
        DataClass  = getattr(medmnist, info["python_class"])
        self._data = DataClass(split=split, download=True, size=28)
        self.transform = transform

        # Pre-extract numpy arrays for fast indexing
        self.images = self._data.imgs          # (N, 28, 28, C) or (N, 28, 28)
        self.labels = self._data.labels        # (N, 1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]                 # numpy array
        label = int(self.labels[idx][0])

        # Convert numpy → PIL RGB *before* transforms so that
        # Normalize always receives a [3, H, W] tensor, never [1, H, W].
        from PIL import Image
        if img.ndim == 2:
            pil_img = Image.fromarray(img, mode="L").convert("RGB")
        elif img.shape[-1] == 1:
            pil_img = Image.fromarray(img[:, :, 0], mode="L").convert("RGB")
        else:
            pil_img = Image.fromarray(img).convert("RGB")

        if self.transform:
            tensor = self.transform(pil_img)   # always [3, 224, 224]
        else:
            import numpy as np
            tensor = torch.tensor(
                np.array(pil_img), dtype=torch.float32
            ).permute(2, 0, 1) / 255.0

        return tensor, label


# ── Cached full training dataset (partitioned per client) ─────────────────────

_train_dataset: OrganAMNISTDataset | None = None
_partition_indices: list[list[int]] | None = None


def _get_partition_indices(
    num_partitions: int,
    partitioner_type: str,
    alpha: float,
    num_classes_per_partition: int,
) -> list[list[int]]:
    """Build per-client index lists from the full training set."""
    global _train_dataset, _partition_indices

    # Initialise full training set once
    if _train_dataset is None:
        _train_dataset = OrganAMNISTDataset(split="train", transform=None)

    n = len(_train_dataset)
    labels = np.array([int(_train_dataset.labels[i][0]) for i in range(n)])

    ptype = partitioner_type.lower()

    if ptype == "iid":
        indices = np.random.permutation(n)
        return [list(indices[i::num_partitions]) for i in range(num_partitions)]

    elif ptype == "dirichlet":
        # Sample Dirichlet distribution per class
        class_indices = [np.where(labels == c)[0].tolist()
                         for c in range(NUM_CLASSES)]
        partitions = [[] for _ in range(num_partitions)]
        rng = np.random.default_rng(42)
        for cls_idx in class_indices:
            proportions = rng.dirichlet([alpha] * num_partitions)
            proportions = (proportions * len(cls_idx)).astype(int)
            # Fix rounding so all samples are assigned
            proportions[-1] = len(cls_idx) - proportions[:-1].sum()
            rng.shuffle(cls_idx)
            start = 0
            for p, count in enumerate(proportions):
                partitions[p].extend(cls_idx[start: start + count])
                start += count
        return partitions

    elif ptype == "pathological":
        # Sort by class, then distribute consecutive chunks
        sorted_idx = np.argsort(labels)
        chunks = np.array_split(sorted_idx, num_partitions * num_classes_per_partition)
        partitions = [[] for _ in range(num_partitions)]
        for i, chunk in enumerate(chunks):
            partitions[i % num_partitions].extend(chunk.tolist())
        return partitions

    else:
        raise ValueError(f"Unknown partitioner: '{partitioner_type}'")


# ── Public data loading API ───────────────────────────────────────────────────

def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    partitioner_type: str = "iid",
    alpha: float = 0.5,
    num_classes_per_partition: int = 3,
):
    """Return (trainloader, valloader) for a given client."""
    global _train_dataset, _partition_indices

    # Build partition map once per process
    if _partition_indices is None:
        _partition_indices = _get_partition_indices(
            num_partitions, partitioner_type,
            alpha, num_classes_per_partition,
        )

    indices = _partition_indices[partition_id]

    # 80/20 local train/val split
    split_at = int(0.8 * len(indices))
    train_idx = indices[:split_at]
    val_idx   = indices[split_at:]

    # Build datasets with transforms applied
    train_ds = OrganAMNISTDataset(split="train", transform=train_tf)
    val_ds   = OrganAMNISTDataset(split="train", transform=val_tf)

    trainloader = DataLoader(
        Subset(train_ds, train_idx),
        batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True,
    )
    valloader = DataLoader(
        Subset(val_ds, val_idx),
        batch_size=batch_size, num_workers=0, pin_memory=True,
    )
    return trainloader, valloader


def load_centralized_dataset(batch_size: int = 64) -> DataLoader:
    """Return a DataLoader over the full OrganAMNIST test split."""
    test_ds = OrganAMNISTDataset(split="test", transform=val_tf)
    return DataLoader(test_ds, batch_size=batch_size, num_workers=0)


# ── Model ─────────────────────────────────────────────────────────────────────

class FederatedResNet(nn.Module):
    """ResNet-18 pretrained on ImageNet, fine-tuned for OrganAMNIST (11 classes).

    Fine-tuning modes:
      - 'full'      : All parameters trainable.
      - 'head_only' : Frozen backbone, only the classifier head is trained.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, mode: str = "full"):
        super().__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        if mode == "head_only":
            for param in self.model.parameters():
                param.requires_grad = False

        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ── Training & evaluation ─────────────────────────────────────────────────────

def train(
    net: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict:
    """Run local training epochs and return metrics."""
    net.to(device)
    net.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(trainloader),
    )

    total_loss, correct, total = 0.0, 0, 0

    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return {
        "train_loss": total_loss / (epochs * len(trainloader)),
        "train_acc":  correct / total if total > 0 else 0.0,
    }


def test(
    net: nn.Module,
    testloader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate and return (avg_loss, accuracy)."""
    net.to(device)
    net.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            total_loss += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return (
        total_loss / len(testloader) if len(testloader) > 0 else 0.0,
        correct / total if total > 0 else 0.0,
    )

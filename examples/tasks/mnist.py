"""Compare autoencoder batch sizes using the same MNIST training and evaluation images."""

import asyncio
import gzip
import hashlib
from dataclasses import dataclass
from struct import unpack
from urllib.request import urlopen

from ml_assets import ASSET_DIR
from workflow import env

from flyteplugins.dorbit import Dorbit

DATA = ASSET_DIR / "mnist"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist"
ARCHIVES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
}
TRAIN_SIZE = 512
EVAL_SIZE = 128
SEED = 42


def prepare():
    """Download the two original image archives and verify their SHA-256 digests."""
    DATA.mkdir(parents=True, exist_ok=True)
    for name, digest in ARCHIVES.items():
        path = DATA / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(f"{MIRROR}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"MNIST checksum mismatch for {name}")
        path.write_bytes(data)


def _images(name: str, count: int, device: str):
    import torch

    with gzip.open(DATA / name, "rb") as stream:
        magic, available, rows, columns = unpack(">4I", stream.read(16))
        if magic != 2051 or available < count or (rows, columns) != (28, 28):
            raise ValueError(f"Invalid MNIST image archive: {name}")
        pixels = bytearray(stream.read(count * rows * columns))
    images = torch.frombuffer(pixels, dtype=torch.uint8).reshape(count, rows * columns)
    return images.to(device=device, dtype=torch.float32).div_(255.0)


@dataclass
class Trial:
    batch_size: int
    validation_mse: float
    device: str
    device_name: str = ""


@dataclass
class Comparison:
    trials: list[Trial]
    best: Trial


@env.task
async def train(batch_size: int, device: str) -> Trial:
    import torch
    from torch import nn

    train_images = _images("train-images-idx3-ubyte.gz", TRAIN_SIZE, device)
    eval_images = _images("t10k-images-idx3-ubyte.gz", EVAL_SIZE, device)
    torch.manual_seed(SEED)
    model = nn.Sequential(
        nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 784), nn.Sigmoid()
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    shuffle = torch.Generator().manual_seed(SEED)
    model.train()
    for _ in range(2):
        order = torch.randperm(TRAIN_SIZE, generator=shuffle).to(device)
        for indices in order.split(batch_size):
            batch = train_images[indices]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        mse = nn.functional.mse_loss(model(eval_images), eval_images).item()
    actual = train_images.device
    name = torch.cuda.get_device_name(actual) if actual.type == "cuda" else actual.type
    return Trial(batch_size, mse, actual.type, name)


@env.task(prefix="mnist")
async def pipeline(device: str = "cuda", max_concurrent_trials: int = 2) -> Comparison:
    if max_concurrent_trials < 1:
        raise ValueError("max_concurrent_trials must be positive")
    gpu_train = train.override(plugin_config=Dorbit(gpu_count=1))
    slots = asyncio.Semaphore(max_concurrent_trials)

    async def run_trial(size: int) -> Trial:
        async with slots:
            return await gpu_train(batch_size=size, device=device)

    trials = await asyncio.gather(run_trial(32), run_trial(128))
    return Comparison(trials, min(trials, key=lambda trial: trial.validation_mse))

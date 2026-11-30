"""Classify held-out bean leaf photos in parallel on Dorbit."""

import asyncio
from dataclasses import dataclass
from zipfile import ZipFile

from ml_assets import ASSET_DIR
from workflow import env

from flyteplugins.dorbit import Dorbit

MODEL_ID = "fxmarty/resnet-tiny-beans"
MODEL_REVISION = "3f07997c0b607f8f06187003a8889738c49382c6"
DATASET_ID = "AI-Lab-Makerere/beans"
DATASET_REVISION = "27aa014ce09b193e1a6f58112d4a66e0eddb69c5"
DIRECTORY = ASSET_DIR / "beans"
MODEL_DIR = DIRECTORY / "model"

# Take the first two numbered test photos in each of the three classes.
TEST_PHOTOS = tuple(
    f"test/{label}/{label}_test.{index}.jpg"
    for index in (0, 1)
    for label in ("angular_leaf_spot", "bean_rust", "healthy")
)


def prepare() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        local_dir=MODEL_DIR,
    )
    archive = hf_hub_download(
        DATASET_ID,
        filename="data/test.zip",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    with ZipFile(archive) as photos:
        for path in TEST_PHOTOS:
            photos.extract(path, DIRECTORY)


@dataclass
class Prediction:
    image: str
    label: str
    confidence: float


@env.task
async def classify_batch(photos: list[str], device: str) -> list[Prediction]:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(
        MODEL_DIR, local_files_only=True, use_fast=False
    )
    model = (
        AutoModelForImageClassification.from_pretrained(
            MODEL_DIR, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    images = []
    for photo in photos:
        if photo not in TEST_PHOTOS:
            raise ValueError(f"Unknown test photo: {photo}")
        with Image.open(DIRECTORY / photo) as image:
            images.append(image.convert("RGB"))

    with torch.inference_mode():
        inputs = processor(images=images, return_tensors="pt").to(device)
        probabilities = model(**inputs).logits.softmax(dim=-1)
        confidence, indices = probabilities.max(dim=-1)

    return [
        Prediction(photo, model.config.id2label[index], score)
        for photo, index, score in zip(
            photos, indices.tolist(), confidence.tolist(), strict=True
        )
    ]


@env.task(prefix="beans")
async def pipeline(device: str = "cuda", batch_size: int = 3) -> list[Prediction]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    classify = classify_batch.override(plugin_config=Dorbit(gpu_count=1))
    batches = await asyncio.gather(
        *(
            classify(photos=list(TEST_PHOTOS[i : i + batch_size]), device=device)
            for i in range(0, len(TEST_PHOTOS), batch_size)
        )
    )
    return [prediction for batch in batches for prediction in batch]

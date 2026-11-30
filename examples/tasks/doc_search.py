"""Rank short passages from the Flyte SDK documentation by semantic similarity."""

import asyncio
from dataclasses import dataclass

from ml_assets import ASSET_DIR
from workflow import env

from flyteplugins.dorbit import Dorbit

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_DIR = ASSET_DIR / "doc-search"
DOCS = "https://github.com/flyteorg/flyte-sdk/blob/v2.13.2/examples"
DEFAULT_QUESTION = "How can I rerun just the steps that failed?"
TOP_K = 3


@dataclass
class Passage:
    title: str
    source: str
    paragraph: str


@dataclass
class SearchHit(Passage):
    score: float


# Short excerpts from public Flyte 2.13.2 guides, with Markdown markup removed.
PASSAGES = [
    Passage(
        "Recover a run with --recover",
        f"{DOCS}/rerun/README.md",
        "A whole new run with the same inputs, but actions that already succeeded "
        "are reused as-is. Only what failed or never ran executes.",
    ),
    Passage(
        "Queues",
        f"{DOCS}/queues/README.md",
        "These examples demonstrate how to route tasks to named queues and how queue "
        "configuration shapes the behavior of bursts of work.",
    ),
    Passage(
        "Full build deployment",
        f"{DOCS}/deploy_patterns/full_build/README.md",
        "This example demonstrates how to configure Flyte to completely copy your code "
        "into the container and disable Flyte's default fast deployment system.",
    ),
    Passage(
        "Retries and timeouts",
        f"{DOCS}/retries_timeout/README.md",
        "deadline is absolute and overrides retries: once it fires, no further "
        "attempts run.",
    ),
    Passage(
        "Retry a task after an out-of-memory error",
        f"{DOCS}/higher_order_patterns/README.md#automatic-memory-scaling-oom-retrier",
        "The OOM retrier pattern provides automatic memory scaling, starting with "
        "minimal resources and increasing allocation only when necessary.",
    ),
    Passage(
        "Multiple environments",
        f"{DOCS}/multi_env/README.md",
        "In many real-world machine learning applications, different components of "
        "your workflow may require different dependencies or configurations.",
    ),
]


def prepare():
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    )


def top_three(hits: list[SearchHit]) -> list[SearchHit]:
    return sorted(hits, key=lambda hit: (-hit.score, hit.source))[:TOP_K]


@env.task
async def search_shard(
    question: str, passages: list[Passage], device: str
) -> list[SearchHit]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).to(device).eval()
    )
    documents = [f"{p.title}. {p.paragraph}" for p in passages]
    batch = tokenizer(
        [question, *documents],
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        tokens = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1)
        vectors = torch.nn.functional.normalize(pooled, dim=1)
        scores = (vectors[1:] @ vectors[0]).cpu().tolist()

    return top_three(
        [
            SearchHit(p.title, p.source, p.paragraph, score)
            for p, score in zip(passages, scores, strict=True)
        ]
    )


@env.task(prefix="doc-search")
async def pipeline(
    question: str = DEFAULT_QUESTION, device: str = "cuda"
) -> list[SearchHit]:
    """Send three passages per worker and return the best three across all shards."""
    if not question.strip():
        raise ValueError("Enter a question to search for")
    search = search_shard.override(plugin_config=Dorbit(gpu_count=1))
    results = await asyncio.gather(
        *(
            search(question=question, passages=PASSAGES[i : i + 3], device=device)
            for i in range(0, len(PASSAGES), 3)
        )
    )
    return top_three([hit for shard in results for hit in shard])

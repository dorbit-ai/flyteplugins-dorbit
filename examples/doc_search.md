# Search the Flyte documentation

Ask a question in English and retrieve the three closest passages from six short Flyte guides. The `pipeline` task sends three passages and the question to each `search_shard` task. Each task computes embeddings and returns the passage text, source URL and cosine similarity. The pipeline sorts the combined results by score, using the source URL to break ties. [Workflow code](tasks/doc_search.py)

## Model and passages

The workers use the English `all-MiniLM-L6-v2` sentence encoder. They average the token embeddings over non-padding tokens, normalize each vector and take its dot product with the normalized question. Preparation downloads the tokenizer, model configuration and approximately 91 MB of safetensors weights. The workers load this snapshot from their Python environment. [Pinned model and usage](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The task bundles six public excerpts from the Flyte SDK v2.13.2 example guides. They cover reruns, queues, deployment, retries, memory limits and task environments. Each search result links to the source of its passage. [Flyte example guides](https://github.com/flyteorg/flyte-sdk/tree/v2.13.2/examples) · [Upstream GPU embedding example](https://github.com/flyteorg/flyte-sdk/blob/v2.13.2/examples/ml/embed_streamed.py)

## Run on Dorbit

Follow the [ML example setup](../README.md#run-the-ml-examples-on-dorbit), then run the search from the repository root. It requests two billable GPUs, one for each group of passages.

```sh
python examples/run_gpu.py --example doc-search
```

To search for a different question, add `--question 'How can I bake my application code into the container image?'`. Each hit includes the passage title, source URL, paragraph, and similarity score. A higher score indicates a closer match to the question.

## Optional local CPU test

To run the same search on your CPU, run these commands from the repository root.

```sh
python -m pip install -e '.[demo,ml]'
python examples/prepare_ml.py doc-search
python examples/rehearse.py --example doc-search
```

You can also pass `--question` to `rehearse.py`.

# Flyte tasks on Dorbit GPU leases

`flyteplugins-dorbit` is a Flyte 2 connector for running Python tasks on GPUs leased through the Dorbit Compute API. The connector starts the task over SSH and reports success after Dorbit confirms the GPU has been released.

## Prerequisites

Use Python 3.11 or 3.12. For a local run, install the connector from the repository root. This also installs the [Dorbit Compute SDK](https://github.com/dorbit-ai/dorbit-sdk).

```sh
python -m pip install '.[operator]'
```

When submitting to a configured Flyte cluster, install the plugin with `python -m pip install .` on your machine.

### Get a Dorbit API key

1. Sign up at [dorbit.ai](https://dorbit.ai), verify your account, and sign in. Accept the current terms and fund your balance under **Credits** before leasing a GPU.
2. Open **API keys** in the account menu. Enter a **Key name**, select **GPU leases**, and click **Create key**. Copy the key when it appears.
3. For a local run, set the key in the terminal where you will run Flyte. On a shared cluster, the team that manages Flyte configures the key for the connector and its background cleanup process.

   ```sh
   export DORBIT_API_KEY="your-copied-key"
   ```

### Configure S3 access

Use an S3 bucket that your AWS credentials can read from and write to. Replace `my-bucket` with its name.

```sh
bucket="my-bucket"
export DORBIT_FLYTE_S3_ROOT="s3://$bucket/flyte-data"
export DORBIT_FLYTE_CONTROL_S3_ROOT="s3://$bucket/dorbit-controls"
```

## Flyte pipeline tutorial

The [Flyte Slurm example](https://github.com/flyteorg/flyte-sdk/blob/v2.13.2/examples/plugins/slurm/slurm_pipeline_example.py) runs `prepare` and `evaluate` on Kubernetes and sends `train` to Slurm.

```python
dataset = await prepare(rows=rows)
model = await train(dataset=dataset, steps=steps)
return await evaluate(model=model)
```

`prepare` builds a dataset directory, `train` writes a model file, and `evaluate` reads that file.

In the Dorbit version, only `train` runs on a GPU leased from Dorbit. In the local run below, `prepare` and `evaluate` run on your machine. On a Flyte cluster on Kubernetes, they run in CPU pods.

The `@train_env.task` decorator uses the Flyte task environment defined below for `train`. Its `plugin_config` requests one GPU from Dorbit. The `prepare` and `evaluate` steps are the same as in the Flyte Slurm example.

The example uses a published worker image. Each attempt to run `train` requests one billable GPU lease.

```python
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import flyte
from flyte.io import Dir, File
from flyteplugins.dorbit import Dorbit

train_env = flyte.TaskEnvironment(
    name="file-pipeline-train",
    image=flyte.Image.from_base(
        "public.ecr.aws/t6a2n2z3/dorbit/flyte-worker@"
        "sha256:693e655879c4d69d4d25b73aea6132329a134884e2f0aecc217642f3b72217ac"
    ),
    plugin_config=Dorbit(gpu_count=1),
)


@train_env.task(cache="auto", retries=2)
async def train(dataset: Dir, steps: int = 100) -> File:
    local_dir = Path(await dataset.download())
    with (local_dir / "train.csv").open() as data:
        rows = sum(1 for _ in data)
    with TemporaryDirectory() as work:
        model = Path(work) / "model.txt"
        model.write_text(f"rows={rows} steps={steps} node={os.uname().nodename}\n")
        return await File.from_local(model)
```

Flyte passes both arguments as standard task inputs. `steps` is an integer, and `dataset` is a `Dir` pointing to the files that `prepare` uploaded to S3. The Dorbit worker downloads those files before `train` starts, so `await dataset.download()` returns the local directory.

`train()` returns `model.txt` as a Flyte `File`, and the Dorbit worker uploads it to S3. After Dorbit releases the GPU, `evaluate` opens the file and reads the summary.

Run the [standalone example](examples/tasks/file_pipeline.py) from the repository root after completing the prerequisites.

```sh
flyte run --local --raw-data-path "${DORBIT_FLYTE_S3_ROOT%/}/runs" examples/tasks/file_pipeline.py pipeline
```

To submit the same workflow to a configured Flyte cluster, run `python examples/tasks/file_pipeline.py`.

## Machine learning examples

The `pipeline` task runs on your machine. It sends training or inference tasks to GPUs leased from Dorbit and combines their results. With the default inputs, each example requests two billable single-GPU leases.

| Example | What the workflow returns | Code and instructions |
| --- | --- | --- |
| Search Flyte documentation | The three most relevant paragraphs from six public Flyte guides, with source URLs and cosine scores | [Tasks](examples/tasks/doc_search.py) · [Search guide](examples/doc_search.md) |
| Classify bean leaves | A disease or healthy label and its confidence for each of six held-out photos | [Tasks](examples/tasks/beans.py) · [Image classification guide](examples/beans.md) |
| Compare MNIST batch sizes | Reconstruction error on the same 128 evaluation images for each batch size, plus the best trial | [Tasks](examples/tasks/mnist.py) · [Training guide](examples/mnist.md) |

### Run the ML examples on Dorbit

The published ML worker includes PyTorch, the models, and the datasets for all three examples. [Worker images](https://gallery.ecr.aws/t6a2n2z3/dorbit/flyte-worker)

After completing the [prerequisites](#prerequisites), run the command for your example from the repository root.

```sh
python examples/run_gpu.py --example doc-search
python examples/run_gpu.py --example beans
python examples/run_gpu.py --example mnist
```

To try a different ML worker, set `DORBIT_EXAMPLE_IMAGE` to its full image address and digest. It must include the dependencies and data for the chosen example.

### Optional local CPU test

You can test the same workflow on your CPU before leasing a GPU. For example, these commands install the dependencies, download the MNIST data, and run both training trials locally.

```sh
python -m pip install -e '.[demo,ml]'
python examples/prepare_ml.py mnist
python examples/rehearse.py --example mnist
```

For document search or bean classification, replace `mnist` with `doc-search` or `beans` in both commands.

## Run a GPU task

The local connector uses the [prerequisites](#prerequisites). On a shared Flyte cluster, the team that manages Flyte configures the connector once.

### Configure the connector

Install the connector from this checkout with Python 3.11 or 3.12. For a local run, use your workflow's Python environment. On a shared cluster, install it for both the connector and its background cleanup process (`flyteplugins-dorbit-sweep`). Configure both processes for the same Dorbit account.

```sh
python -m pip install '.[operator]'
```

The `operator` extra installs boto3 for S3 access and the [Dorbit Compute SDK](https://github.com/dorbit-ai/dorbit-sdk) for GPU leases.

The SDK connects to the Dorbit Compute API at `https://dorbit.ai/api/compute/v1` by default. Dorbit selects the cloud provider from the GPU requirements.

| Setting | Purpose |
| --- | --- |
| `DORBIT_COMPUTE_URL` | Optional base URL for a different deployment of the Dorbit Compute API. |
| `DORBIT_FLYTE_ALLOWED_IMAGES` | Optional cluster policy. Set a comma-separated list of permitted image digests (full repository addresses). By default, tasks can use any compatible worker image pinned by digest. |
| `DORBIT_FLYTE_MAX_HOURLY_USD` | Maximum hourly price for the whole GPU node, $0.50 by default. Dorbit reserves wallet credit based on this limit and the lease duration. |
| `DORBIT_FLYTE_TTL_SECONDS` | Maximum lease duration in seconds, 900 by default (range 1 to 604800). The clock starts when Dorbit accepts the request. |
| `DORBIT_FLYTE_MIN_DISK_GIB` | Minimum disk per node, 50 GiB by default. Include space for the image, task inputs and outputs. |
| `DORBIT_FLYTE_GPU_MODELS` | Optional comma-separated GPU models. Omit to let Dorbit choose. |
| `DORBIT_FLYTE_S3_ROOT` | S3 prefix for task data, scoped to one trusted Flyte project and domain. |
| `DORBIT_FLYTE_CONTROL_S3_ROOT` | Separate S3 prefix for the connector's records. Keep it private to the connector and its cleanup process. |
| `DORBIT_FLYTE_REGISTRY_AUTH_FILE` | Optional path to [pull credentials for private worker images](#use-your-own-worker-image). |
| `DORBIT_FLYTE_CODE_S3_ROOT` | Optional S3 prefix if your Flyte deployment stores registered task code separately from task data. |
| `DORBIT_FLYTE_STATE_DIR` | Local directory for recovery after a restart. Use permissions `0700`. Defaults to `~/.local/state/flyteplugins-dorbit`. |

#### S3 permissions

Grant the local AWS profile or the connector's IAM role `s3:ListBucket` and `s3:ListBucketVersions` on the buckets containing the data and control prefixes. Grant `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject`, and `s3:DeleteObjectVersion` on objects under those two prefixes. If you set `DORBIT_FLYTE_CODE_S3_ROOT`, also grant `s3:GetObject` on the task code there. [AWS S3 permissions reference](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-with-s3-policy-actions.html)

The leased GPU machine needs HTTPS access to S3 to download task code and inputs and upload results. The connector provides time-limited access to those files. Install the same version of the plugin on the connector and in the worker image.

#### Start the lease cleanup process

Run `flyteplugins-dorbit-sweep` as the same Unix user as the connector, with the same state directory on a local POSIX filesystem and the same S3 prefixes. It checks outstanding leases and completes cleanup if the connector stops. Dorbit enforces the lease duration even if both processes are offline.

```sh
flyteplugins-dorbit-sweep --watch
```

#### Deploy the connector on a Flyte cluster

Start a connector server reachable only by the Flyte control plane. Use the same environment settings and persistent state as the lease cleanup process.

```sh
c0 --port 8000 --modules flyteplugins.dorbit.connector
```

Route Flyte tasks of type `dorbit-function` to the connector's gRPC endpoint using your cluster's service address, port and authentication settings. [Local Kubernetes configuration example](examples/kubernetes-routing.yaml) · [Flyte integration documentation](https://www.union.ai/docs/v2/flyte/integrations/)

### Write and submit your task

If you submit to a configured cluster, install the plugin in your workflow's Python environment with `python -m pip install .` from this checkout. Import `Dorbit` from `flyteplugins.dorbit` and set `plugin_config=Dorbit(gpu_count=n)` on the task environment, where `n` is the number of GPUs your task needs. Set the environment’s `image` to a worker image pinned by its registry digest, as in the [tutorial](#flyte-pipeline-tutorial). Flyte sends your Python code and task inputs when you submit the workflow.

| Task input or output | How to use it |
| --- | --- |
| Inline inputs and outputs | Pass or return numbers, strings, collections, and serializable dataclasses. |
| Directory input | Accept a top-level `flyte.io.Dir` under the configured Flyte S3 data prefix. |
| File output | Return a top-level `flyte.io.File` with `await File.from_local(path)`. Each file keeps its filename and can be up to 5 GiB. |

File inputs, directory outputs, and Flyte datasets are unsupported. The GPU task must use Flyte's default resolver and run without checkpoint recovery, task-level secrets, or calls to other Flyte tasks.

Submit your workflow to your configured Flyte cluster with `flyte run workflow.py task_name`, using your own Python filename and entry-point task. To run the workflow on your machine and send only its Dorbit tasks to leased GPUs, use the local connector and an S3 data path under `DORBIT_FLYTE_S3_ROOT`.

```sh
flyte run --local --raw-data-path "${DORBIT_FLYTE_S3_ROOT%/}/runs" workflow.py task_name
```

### Use your own worker image

If your task imports additional libraries, extend the published Linux/amd64 worker. It includes Python 3.12, Flyte, the Dorbit plugin, and the SSH service used to start GPU tasks.

```dockerfile
FROM public.ecr.aws/t6a2n2z3/dorbit/flyte-worker@sha256:693e655879c4d69d4d25b73aea6132329a134884e2f0aecc217642f3b72217ac
RUN uv pip install --python /opt/flyte-env/bin/python 'numpy==2.2.6'
```

Replace `REGISTRY/REPOSITORY` with a repository you can push to. Build and publish the image, then use the resulting `REGISTRY/REPOSITORY@sha256:…` address in `flyte.Image.from_base(...)`.

```sh
docker buildx build --platform linux/amd64 --provenance=false --push -t REGISTRY/REPOSITORY:v1 .
docker buildx imagetools inspect REGISTRY/REPOSITORY:v1
```

Dorbit can pull public images directly. For a private image, put pull credentials in a JSON file readable only by the connector's account. Use the exact registry and repository name as the key.

```json
{
  "registry.example.com/team/worker": {
    "username": "pull-user",
    "password": "registry-pull-token"
  }
}
```

Set `DORBIT_FLYTE_REGISTRY_AUTH_FILE` to the file path for the connector and its cleanup process. The connector passes the matching credentials to the Dorbit Compute SDK when requesting the lease. If Kubernetes also runs CPU tasks using that private image, configure image pull access for those pods.

## Execution and recovery

If Flyte resubmits the same task attempt, the connector reuses its lease. The task runs at most once per attempt, even if the GPU worker restarts. If the worker stops before it returns a result, the connector releases the lease at the deadline. A Flyte retry starts a new attempt and can run the task again.

After a restart, use the previous `DORBIT_FLYTE_STATE_DIR` and S3 prefixes so the connector can recover outstanding leases. Run `flyteplugins-dorbit-sweep` for a single cleanup pass, or use `--watch` to keep it running.

### Upgrading from the previous RunPod connector

Let outstanding tasks finish with the previous connector and cleanup process before upgrading. Keep the same state directory so the new connector can return results for completed attempts.

## Tests

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

The tests run on a local CPU with test services for the Dorbit Compute API and S3. They check task results, errors, cancellation, recovery after a restart, and GPU lease release.

## License

[Apache License 2.0](LICENSE)

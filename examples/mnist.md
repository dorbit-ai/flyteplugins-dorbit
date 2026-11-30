# Compare batch sizes on MNIST

The `pipeline` task runs two training trials concurrently by default. Each call to `train` uses a different batch size to train a fresh PyTorch autoencoder on handwritten digits. On Dorbit, each trial uses one leased GPU. The pipeline returns both reconstruction errors and selects the batch size with the lowest error. [Flyte tasks](tasks/mnist.py) · [Upstream Flyte grid search](https://github.com/flyteorg/flyte-sdk/blob/v2.13.2/examples/ml/gridsearch_gpu.py)

## Data and model

Preparation downloads the original MNIST training and test image archives (about 11 MiB together) and checks both SHA-256 digests. Each trial reads the first 512 training images and uses the first 128 images from the separate test archive for model selection. Reconstruction uses the image itself as its target. [Training images](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) · [Test images](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) · [Torchvision dataset source](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/datasets/mnist.py)

The autoencoder starts from random weights with seed 42. Its encoder maps 784 normalized pixels into 32 ReLU activations. Its decoder reconstructs the 784 pixels with a sigmoid output. Both trials use Adam at a learning rate of 0.001 and see the same shuffled images in the same order for two epochs. Batch size 32 therefore gets 32 optimizer updates, while batch size 128 gets eight. `validation_mse` averages squared reconstruction error over all 128 × 784 evaluation pixels. The result ranks these two conditions on this small subset.

## Run on Dorbit

Follow the [ML example setup](../README.md#run-the-ml-examples-on-dorbit), then run both training trials from the repository root. Each trial requests one billable GPU lease.

```sh
python examples/run_gpu.py --example mnist
```

To run the trials one at a time, add `--max-concurrent-trials 1`. Flyte waits for the first trial to finish before submitting the second.

Compare `validation_mse` in the two entries under `trials`. The `best` entry contains the trial with the lower error. Check `device` and `device_name` in each trial to see where it ran.

## Optional local CPU test

To train and compare both models on your CPU, run these commands from the repository root.

```sh
python -m pip install -e '.[demo,ml]'
python examples/prepare_ml.py mnist
python examples/rehearse.py --example mnist
```

You can also pass `--max-concurrent-trials 1` to `rehearse.py`.

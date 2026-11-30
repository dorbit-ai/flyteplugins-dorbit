# Classify bean leaf photos

The `pipeline` task splits six held-out field photos into two batches of three. For each batch, `classify_batch` loads a small ResNet and returns the predicted class and its probability for each photo. The pipeline combines the predictions in input order. [Workflow code](tasks/beans.py) · [Upstream Flyte image classification example](https://github.com/flyteorg/flyte-sdk/tree/v2.13.2/examples/ml/image_classification)

## Model and images

The model was trained on the three classes in the Makerere AI Lab Beans dataset. The example reads the class names from the checkpoint configuration and uses its image processor. Preparation downloads a 772 KB safetensors checkpoint and its two configuration files. [Model and weights at the pinned revision](https://huggingface.co/fxmarty/resnet-tiny-beans/tree/3f07997c0b607f8f06187003a8889738c49382c6)

The images were photographed in Uganda and annotated by crop research experts. Preparation downloads the 17.7 MB test archive once and extracts photos numbered 0 and 1 from each class. The workers read those six JPEGs from their prepared environment. [Makerere dataset](https://github.com/AI-Lab-Makerere/ibean/tree/6bea90a2a1e6378b134f2941fba43e3d6c5b4373) · [Pinned test archive](https://huggingface.co/datasets/AI-Lab-Makerere/beans/blob/27aa014ce09b193e1a6f58112d4a66e0eddb69c5/data/test.zip)

## Run on Dorbit

Follow the [ML example setup](../README.md#run-the-ml-examples-on-dorbit), then run the classifier from the repository root. By default it requests two billable GPUs, one for each batch of three photos.

```sh
python examples/run_gpu.py --example beans
```

Each prediction includes the image path, the predicted label, and its confidence. Compare the label with the class in the image path. For example, `test/healthy/healthy_test.0.jpg` has the annotation `healthy`.

## Optional local CPU test

To classify the same photos on your CPU, run these commands from the repository root.

```sh
python -m pip install -e '.[demo,ml]'
python examples/prepare_ml.py beans
python examples/rehearse.py --example beans
```

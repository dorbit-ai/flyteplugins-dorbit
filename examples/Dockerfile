ARG WORKER_BASE=dorbit-compute-ssh:local
ARG TUTORIAL_BASE=tutorial
FROM ${WORKER_BASE} AS tutorial
# Keep the SSH service on its system Python.
ENV UV_PYTHON_INSTALL_DIR=/opt/flyte-python
RUN python3 -m pip install --no-cache-dir uv==0.12.7 && \
    uv python install 3.12.12 && \
    uv venv --python 3.12.12 /opt/flyte-env
ENV PATH=/opt/flyte-env/bin:$PATH
WORKDIR /opt/flyte-dorbit
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN uv pip install --no-cache --python /opt/flyte-env/bin/python . && \
    ln -s /opt/flyte-env/bin/a0 /usr/local/bin/a0 && \
    ln -s /opt/flyte-env/bin/flyteplugins-dorbit-runner /usr/local/bin/flyteplugins-dorbit-runner && \
    runuser -u tenant -- env PATH=/usr/local/bin:/usr/bin:/bin a0 --help >/dev/null

COPY examples/worker-entrypoint.sh /usr/local/bin/flyte-dorbit-entrypoint
ENTRYPOINT ["/usr/local/bin/flyte-dorbit-entrypoint"]

FROM ${TUTORIAL_BASE} AS base
ARG PYTORCH_WHEELS=https://download.pytorch.org/whl/cu124/torch/
RUN uv pip install --no-cache --python /opt/flyte-env/bin/python \
    --find-links "$PYTORCH_WHEELS" 'torch==2.6.0+cu124' '.[ml]' && \
    python -c 'import torch; assert torch.version.cuda == "12.4"'

FROM base AS assets
COPY examples/example_cli.py examples/prepare_ml.py ./examples/
COPY examples/tasks/*.py ./examples/tasks/
RUN python examples/prepare_ml.py doc-search beans mnist && \
    find /opt/flyte-env/share/flyte-dorbit-examples -type d -name .cache -prune -exec rm -rf {} +

FROM base AS ml
COPY examples/licenses/flyte-sdk.txt /usr/share/doc/flyte-dorbit/apache-2.0.txt
COPY examples/licenses/beans.txt examples/licenses/ml-assets.txt /usr/share/doc/flyte-dorbit/
COPY --from=assets /opt/flyte-env/share/flyte-dorbit-examples /opt/flyte-env/share/flyte-dorbit-examples

FROM base AS smoke

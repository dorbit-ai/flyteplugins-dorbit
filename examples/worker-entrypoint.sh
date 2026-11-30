#!/bin/sh
# Flyte passes its task command as container arguments on Kubernetes.
if [ "${1:-}" = a0 ]; then
    exec "$@"
fi
exec /usr/bin/python3 /usr/local/sbin/dorbit-compute-start "$@"

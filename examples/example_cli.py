"""Select a bundled Flyte example for either submission path."""

import argparse
import json
import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

TASKS = Path(__file__).resolve().parent / "tasks"
ML_EXAMPLES = {"doc-search": "doc_search", "beans": "beans", "mnist": "mnist"}


def load_example(name):
    sys.path.insert(0, str(TASKS))
    sys.dont_write_bytecode = True
    modules = {"smoke": "workflow", "file-pipeline": "file_pipeline", **ML_EXAMPLES}
    return import_module(modules[name])


def example_parser(description, *, extra_examples=()):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--example", choices=["smoke", *extra_examples, *ML_EXAMPLES], default="smoke"
    )
    parser.add_argument("--question", help="natural-language query for doc-search")
    parser.add_argument(
        "--max-concurrent-trials",
        type=int,
        help="maximum simultaneous MNIST training trials (default 2)",
    )
    return parser


def example_inputs(parser, args, device):
    inputs = {} if args.example == "file-pipeline" else {"device": device}
    if args.question is not None:
        if args.example != "doc-search":
            parser.error("--question applies to --example doc-search")
        if not args.question.strip():
            parser.error("--question must contain some text")
        inputs["question"] = args.question
    if args.max_concurrent_trials is not None:
        if args.example != "mnist" or args.max_concurrent_trials < 1:
            parser.error(
                "--max-concurrent-trials requires --example mnist and a positive integer"
            )
        inputs["max_concurrent_trials"] = args.max_concurrent_trials
    return inputs


def print_result(example, value):
    if example == "smoke":
        print(asdict(value))
    else:
        print(json.dumps(value, default=asdict, indent=2, ensure_ascii=False))

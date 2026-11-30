"""Download the fixed models and data for the selected examples."""

import argparse

from example_cli import ML_EXAMPLES, load_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", nargs="+", choices=ML_EXAMPLES)
    for name in parser.parse_args().examples:
        load_example(name).prepare()
        print(f"Prepared {name}", flush=True)


if __name__ == "__main__":
    main()

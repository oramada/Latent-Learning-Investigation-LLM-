"""Export the registered confirmation analysis with JSON-safe scalar types."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import second_round_confirmation_report as registered
from .corpus import write_json


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: native(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [native(item) for item in value]
    return value


def export(directory):
    original = registered.write_json
    try:
        registered.write_json = lambda path,value: write_json(path,native(value))
        return native(registered.report(directory))
    finally:
        registered.write_json = original


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_directory',type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.confirmation_directory)['decision'],indent=2))

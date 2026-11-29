"""Verify fourteen independently allocated, sealed two-case CUDA injected failure jobs."""
import argparse
from pathlib import Path

import verify_bac_hardware_v1 as verifier
from verify_cuda_fresh_groups import verify_group_kind


def aggregate(groups, output):
    return verify_group_kind(groups, output, kind="injected-failures")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups")
    parser.add_argument("output")
    args=parser.parse_args()
    aggregate(verifier.decode(verifier.read_bytes(verifier.ref(Path(args.groups).resolve())),container=list),str(Path(args.output).resolve()))

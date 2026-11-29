"""Reverify six indexed RNG pairs and bind the one- and two-device views."""

import argparse
from pathlib import Path

import verify_bac_hardware_v1 as verifier
from verify_cuda_fresh_groups import verify_paired_groups


def aggregate(groups, output):
    return verify_paired_groups(groups, output, indexed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups")
    parser.add_argument("output")
    args = parser.parse_args()
    aggregate(
        verifier.decode(verifier.read_bytes(verifier.ref(Path(args.groups).resolve())), container=list), str(Path(args.output).resolve())
    )

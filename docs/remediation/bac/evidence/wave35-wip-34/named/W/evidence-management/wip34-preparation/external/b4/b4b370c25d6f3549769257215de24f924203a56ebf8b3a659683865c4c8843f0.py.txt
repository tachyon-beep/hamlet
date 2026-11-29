"""Declare the six isolated two-case indexed RNG jobs using the supplied measured role reservations."""

import argparse
import json
from pathlib import Path

import bac_hardware_protocol_v1 as protocol
from owner_cuda_nondefault_rng import GROUPS, KIND


def prepare(directory, group, controller, child, authority, root, environment):
    if group not in GROUPS:
        raise ValueError("unknown indexed RNG fixture group")
    cases = GROUPS[group]
    if not authority.strip():
        raise ValueError("declaration authority is required")
    for role, expected_role, count in ((controller, "controller", 1), (child, "work-child", len(cases))):
        protocol.validate_record("role", role)
        if any(
            role[key] != expected
            for key, expected in {
                "role": expected_role,
                "count": count,
                "replacement_limit": 0,
                "observer": "work",
                "torch_policy": "work",
                "cuda_policy": "real-work",
                "intra_op": 1,
                "inter_op": 1,
                "debug": True,
            }.items()
        ):
            raise ValueError(f"invalid indexed RNG {expected_role} role")
    if child["id"] != "rng-child" or child["id"] == controller["id"]:
        raise ValueError("the isolated child role must have the distinct ID rng-child")
    tools = root / "tools/bac_hardware"
    imports = [
        {
            "name": "owner_cuda_nondefault_rng",
            "reference": protocol.file_reference(tools / "owner_cuda_nondefault_rng.py"),
            "phases": ["end"],
        }
    ]
    for name in ("torch", "numpy"):
        origins = [d["reference"] for d in environment["dependencies"] if d["name"] == name]
        if len(origins) != 1:
            raise ValueError(f"one frozen {name} dependency origin is required")
        protocol.validate_record("reference", origins[0])
        imports.append({"name": name, "reference": origins[0], "phases": ["end"]})
    # The child-only module is executed as __main__. P3 automatically inventories
    # its actual path and the replay owners and fixtures loaded in that child.
    protocol.file_reference(tools / "child_cuda_nondefault_rng.py")
    validator = protocol.file_reference(tools / "verify_bac_hardware_v1.py")
    transport = protocol.file_reference(tools / "bac_hardware_protocol_v1.py")
    if transport != protocol.file_reference(Path(protocol.__file__)):
        raise ValueError("declarations must use the candidate's exact protocol origin")
    directory.mkdir()

    def put(name, data):
        path = directory / name
        with path.open("x") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        return protocol.file_reference(path)

    put("required-imports.json", imports)
    witness = put("witness-schema.json", {"schema": "bac-hardware-cuda-indexed-rng-payload-v1"})
    fields = dict(
        required_cases=cases, validator=validator, evidence_class="real-cuda", minimum_devices=1 if group.startswith("rng-single-") else 2
    )
    contract = dict(
        schema=protocol.SCHEMA, kind="case-contract", obligation_kind=KIND, witness_schema=witness, roles=[controller, child], **fields
    )
    protocol.validate_record("case-contract", contract)
    reference = put("case-contract.json", contract)
    obligation = dict(id=KIND, kind=KIND, contract=reference, **fields)
    protocol.validate_record("obligation", obligation)
    put("obligation.json", obligation)
    return put(
        "validator-inventory.json",
        {
            "schema": "bac-hardware-validator-inventory-v1",
            "authority": authority,
            "validators": [
                dict(
                    id="p4-cuda-nondefault-rng-v1",
                    kinds=[KIND],
                    validator=validator,
                    dependencies=[transport],
                    contracts=[reference],
                    witness_schemas=[witness],
                    evidence_classes=["real-cuda"],
                )
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("controller-role", "child-role", "environment", "source-root", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--authority", required=True)
    parser.add_argument("--group", required=True, choices=tuple(GROUPS))
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.output.resolve(),
                args.group,
                json.loads(args.controller_role.read_bytes()),
                json.loads(args.child_role.read_bytes()),
                args.authority,
                args.source_root.resolve(),
                json.loads(args.environment.read_bytes()),
            ),
            indent=2,
        )
    )

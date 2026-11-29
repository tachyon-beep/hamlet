"""Create fresh two-GPU trial declarations for a supplied controller reservation."""

import argparse
import json
from pathlib import Path

import bac_hardware_protocol_v1 as protocol
import verify_bac_hardware_v1 as verifier


def prepare(directory, role, authority, *, source_root=None, environment=None, kind="cuda-unindexed-switch"):
    protocol.validate_record("role", role)
    if not authority.strip():
        raise ValueError("supply the declaration authority")
    if (role["role"], role["count"], role["replacement_limit"], role["observer"], role["torch_policy"], role["cuda_policy"]) != (
        "controller",
        1,
        0,
        "work",
        "work",
        "real-work",
    ):
        raise ValueError("a serial real-work GPU controller role is required")
    if (source_root is None) != (environment is None):
        raise ValueError("supply the candidate root and environment together")
    validator_id, owner_path, owner_hash, schema, cases, _ = verifier.CUDA_OWNER_DUTIES[kind]
    imports = None if source_root is None else verifier.cuda_switch_imports(source_root, environment, owner_path)
    if imports is not None and imports[0]["reference"]["sha256"] != owner_hash:
        raise ValueError("switch owner differs from the independently pinned four-family source")
    directory.mkdir()

    def write(name, record):
        path = directory / name
        with path.open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        return protocol.file_reference(path)

    if imports is not None:
        write("required-imports.json", [dict(row, phases=["end"]) for row in imports])
    validator = protocol.file_reference(Path(verifier.__file__))
    witness = write("witness-schema.json", {"schema": schema})
    fields = dict(required_cases=cases, validator=validator, evidence_class="real-cuda", minimum_devices=2)
    contract = dict(schema=protocol.SCHEMA, kind="case-contract", obligation_kind=kind, witness_schema=witness, roles=[role], **fields)
    protocol.validate_record("case-contract", contract)
    contract_ref = write("case-contract.json", contract)
    obligation = dict(id=kind, kind=kind, contract=contract_ref, **fields)
    protocol.validate_record("obligation", obligation)
    write("obligation.json", obligation)
    return write(
        "validator-inventory.json",
        {
            "schema": "bac-hardware-validator-inventory-v1",
            "authority": authority,
            "validators": [
                dict(
                    id=validator_id,
                    kinds=[kind],
                    validator=validator,
                    dependencies=[protocol.file_reference(Path(protocol.__file__))],
                    contracts=[contract_ref],
                    witness_schemas=[witness],
                    evidence_classes=["real-cuda"],
                )
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller-role", required=True, type=Path)
    parser.add_argument("--authority", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--environment", required=True, type=Path)
    parser.add_argument("--kind", choices=verifier.CUDA_OWNER_DUTIES, default="cuda-unindexed-switch")
    args = parser.parse_args()
    result = prepare(
        args.output.resolve(),
        json.loads(args.controller_role.read_text()),
        args.authority,
        kind=args.kind,
        source_root=args.source_root.resolve(),
        environment=json.loads(args.environment.read_text()),
    )
    print(json.dumps(result, indent=2))

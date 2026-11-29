"""Independently verify all thirteen CUDA fresh-initialization group receipts."""

import argparse
from pathlib import Path

import verify_bac_hardware_v1 as verifier


def aggregate(groups, output):
    return verify_paired_groups(groups, output, indexed=False)


def verify_paired_groups(groups, output, *, indexed):
    return verify_group_kind(groups, output, kind="indexed" if indexed else "fresh")


def verify_group_kind(groups, output, *, kind):
    """Verify each sealed original job again and retain each verification receipt."""
    verifier.require(kind in ("fresh","indexed","injected-failures"), "unknown paired group kind")
    indexed = kind == "indexed"
    required_groups = verifier.INDEXED_GROUPS if indexed else verifier.FRESH_GROUPS
    required_cases = verifier.INDEXED_CASES if indexed else verifier.FRESH_CASES
    validator_id = "p4-cuda-nondefault-rng-v1" if indexed else "p4-cuda-fresh-v1"
    if kind == "injected-failures":
        required_groups, required_cases, validator_id = verifier.FAULT_GROUPS, verifier.FAULT_CASES, "p4-cuda-injected-failures-v1"
    dual_order = None
    verifier.require(type(groups) is list and len(groups) == len(required_groups), "thirteen fresh jobs required")
    for row in groups:
        verifier.exact(row, "group spec receipt capture_custody", "fresh aggregate input")
    verifier.same_set([row["group"] for row in groups], list(required_groups), "fresh aggregate coverage")
    destination = Path(output)
    destination.mkdir(mode=0o700, exist_ok=False)
    summaries = []
    baseline = None
    children, controllers, windows, cases = [], [], [], []
    for row in groups:
        group = row["group"]
        original = verifier.load(row["receipt"], "receipt")
        spec_ref = row["spec"]
        spec = verifier.load(spec_ref, "spec")
        verifier.require(original["spec"] == spec_ref and original["job_id"] == group, "fresh original receipt binding")
        check_path = destination / (group + ".json")
        # Caller supplies a separately pinned capture custody reference for every run.
        verifier.load(row["capture_custody"])
        checked = verifier.verify(spec_ref["path"], group, str(check_path), capture_custody_ref=row["capture_custody"])
        same = ("spec", "result", "attempt_id", "job_id", "verifier", "test_outcome", "custody", "hardware", "reasons")
        verifier.require(
            all(original[k] == checked[k] for k in same)
            and checked["custody"] == "satisfied"
            and checked["hardware"] == "satisfied"
            and checked["test_outcome"] == "successful"
            and not checked["reasons"],
            "fresh verified terminal result",
        )
        job = next(j for j in spec["jobs"] if j["id"] == group)
        accepted = []
        verifier.require(len(original["obligations"]) == len(checked["obligations"]), "fresh original obligation count")
        for old, new in zip(original["obligations"], checked["obligations"], strict=True):
            verifier.require(
                {k: v for k, v in old.items() if k != "validator_receipt"} == {k: v for k, v in new.items() if k != "validator_receipt"}
                and new["disposition"] == "satisfied",
                "fresh independently verified obligation",
            )
            verifier.require(len(old["validator_receipt"]) == len(new["validator_receipt"]) == 1, "fresh obligation receipt count")
            original_ref, actual_ref = old["validator_receipt"][0], new["validator_receipt"][0]
            verifier.require(original_ref in original["inventory"] and actual_ref in checked["inventory"], "fresh terminal inventory")
            previous, actual = verifier.load(original_ref), verifier.load(actual_ref)
            keys = set(actual) - {"start", "end", "validation_process"}
            verifier.require(
                set(previous) == set(actual) and all(previous[k] == actual[k] for k in keys), "fresh original validator evidence mismatch"
            )
            if actual["validator_id"] == validator_id:
                accepted.append(actual)
        for receipt in (original, checked):
            classifications = [ref for ref in receipt["inventory"] if Path(ref["path"]).name == "classification.json"]
            verifier.require(len(classifications) == 1, "fresh group classification")
            classification = verifier.load(classifications[0])
            verifier.require(
                classification["spec"] == spec_ref
                and classification["job_id"] == group
                and classification["overall"] == classification["common_custody"] == classification["hardware"] == "satisfied"
                and classification["test_outcome"] == "successful"
                and classification["validator_receipts"] == [o["validator_receipt"][0] for o in receipt["obligations"]],
                "fresh group classification and validator links",
            )
        verifier.require(len(accepted) == 1, "fresh job needs one satisfied fresh component")
        (fresh,) = accepted
        verifier.require(fresh["verdict"] == "satisfied" and fresh["cases"] == required_groups[group], "fresh group cases")
        cases.extend(fresh["cases"])
        candidate = verifier.load(spec["candidate"], "candidate")
        freeze = verifier.load(spec["source_freeze"], "source-freeze")
        grant = verifier.load(freeze["grant"])
        processes = [verifier.load(r, "process") for r in fresh["producer_processes"]]
        verifier.require(len(processes) == 3, "fresh paired controller and children")
        controller = processes[0]
        controllers.append(controller["identity"])
        children.extend(p["identity"] for p in processes[1:])
        result = verifier.load(checked["result"], "job-result")
        controller_end = [
            p
            for r in result["process_records"]
            if (p := verifier.load(r, "process"))["phase"] == "end" and p["process_id"] == controller["process_id"]
        ]
        verifier.require(len(controller_end) == 1, "fresh group controller end")
        windows.append((controller["monotonic_ns"], controller_end[0]["monotonic_ns"]))
        count = 1 if indexed and group.startswith("rng-single-") else 2
        physical = verifier.physical_device_uuids(job["devices"], count)
        if indexed and count == 2:
            if dual_order is None:
                dual_order = physical
            verifier.require(physical == dual_order, "indexed dual visibility changed")
        source = dict(
            head=candidate["head"],
            tree=candidate["tree"],
            authorized_root=candidate["authorized_root"],
            inventory=candidate["inventory"],
            tools=spec["tools"],
            dependencies=verifier.load(spec["dependencies"], "environment")["dependencies"],
            interpreter=verifier.load(spec["dependencies"], "environment")["interpreter"],
            host=controller["identity"]["host"],
            boot_id=controller["identity"]["boot_id"],
            physical=physical[-1:] if indexed else physical,
        )
        if baseline is None:
            baseline = source
        verifier.require(source == baseline, "fresh aggregate source/tool/host/physical mismatch")
        summaries.append(
            dict(
                group=group,
                physical=physical,
                original=row["receipt"],
                verified=verifier.ref(check_path),
                spec=spec_ref,
                capture_custody=row["capture_custody"],
                allocation=grant["allocation_grant"],
                candidate=spec["candidate"],
                source_freeze=spec["source_freeze"],
                case_ids=fresh["cases"],
                children=[p["identity"] for p in processes[1:]],
            )
        )
    verifier.same_set(cases, list(required_cases), "fresh aggregate exact case union")
    verifier.unique(
        [(p["host"], p["boot_id"], p["pid"], p["start_identity"]) for p in controllers + children], "fresh aggregate process identities"
    )
    windows.sort()
    verifier.require(all(left[1] < right[0] for left, right in zip(windows, windows[1:])), "overlapping fresh physical group intervals")
    if indexed:
        verifier.require(
            dual_order is not None and baseline["physical"] == dual_order[1:], "single and dual target must be the same physical GPU"
        )
    label = "indexed-rng" if indexed else kind
    return verifier.publish(
        str(destination / (label + "-group-verification.json")),
        dict(
            schema="bac-hardware-" + label + "-group-verification-v1",
            verdict="satisfied",
            groups=summaries,
            signed_scope="Injected failure H9/H10 component only"
            if kind == "injected-failures"
            else "Explicit indexed RNG component only"
            if indexed
            else "Fresh-initialization component only",
            source=baseline,
            verifier=verifier.ref(Path(__file__)),
            case_count=len(cases),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", help="JSON list of externally pinned spec, receipt and capture custody references per group")
    parser.add_argument("output", help="new absolute directory outside all sealed inputs")
    args = parser.parse_args()
    aggregate(
        verifier.decode(verifier.read_bytes(verifier.ref(Path(args.groups).resolve())), container=list), str(Path(args.output).resolve())
    )

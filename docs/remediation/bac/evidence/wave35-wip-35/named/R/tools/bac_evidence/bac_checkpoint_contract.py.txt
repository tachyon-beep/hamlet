"""Contract-bound, additive checkpoint evidence selection and local materialization; no Git or runtime calls.

The receipt is root supplied. This tool checks evidence structure and exact bytes, not qualification.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

SHA = re.compile(r"[0-9a-f]{64}\Z")
TREE = re.compile(r"[0-9a-f]{40}\Z")
PREFIX = "docs/remediation/bac/evidence/"
STATUSES = {"PASSED", "FAILED", "INTERRUPTED", "UNRUN", "DIAGNOSTIC", "PARTIAL", "MIXED"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_root(path):
    p = Path(path).absolute()
    need(".." not in p.parts and p.is_dir(), f"invalid root: {p}")
    need(all(not x.is_symlink() for x in (p, *p.parents)), f"symlink root ancestor: {p}")
    return p


def ordinary_absolute(path):
    p = Path(path).absolute()
    need(".." not in p.parts and p.is_file(), f"ordinary file required: {p}")
    need(all(not x.is_symlink() for x in (p, *p.parents)), f"symlink metadata path: {p}")
    return p


def exclusive_absolute(path):
    p = Path(path).absolute()
    need(".." not in p.parts and not p.exists() and not p.is_symlink(), f"exclusive output required: {p}")
    checked_root(p.parent)
    return p


def safe(root, relative, *, file=True):
    root = checked_root(root)
    rel = Path(relative)
    need(
        str(relative) == rel.as_posix() and not rel.is_absolute() and rel.parts and ".." not in rel.parts and "." not in rel.parts,
        f"unsafe path: {relative}",
    )
    need(root.is_dir() and not root.is_symlink(), f"missing or symlink root: {root}")
    p = root
    for part in rel.parts:
        p = p / part
        need(not p.is_symlink(), f"symlink path: {p}")
    need(p.is_file() if file else p.exists(), f"missing path: {p}")
    return p


def output_path(root, relative):
    root = checked_root(root)
    rel = Path(relative)
    need(
        str(relative) == rel.as_posix() and not rel.is_absolute() and rel.parts and ".." not in rel.parts and "." not in rel.parts,
        "unsafe output path",
    )
    need(root.is_dir() and not root.is_symlink(), "missing output root")
    p = root
    for part in rel.parts[:-1]:
        p = p / part
        need(not p.is_symlink(), f"symlink output parent: {p}")
        need(not p.exists() or p.is_dir(), f"non-directory output parent: {p}")
    p = p / rel.parts[-1]
    need(not p.exists() and not p.is_symlink(), f"output exists: {p}")
    return p


def read_json(path):
    value = json.loads(path.read_text())
    need(isinstance(value, dict), f"JSON object required: {path}")
    return value


def check_file(root, ref):
    need(isinstance(ref, dict) and isinstance(ref.get("path"), str) and isinstance(ref.get("sha256"), str), "path/hash reference required")
    need(SHA.fullmatch(ref["sha256"]) is not None, "invalid SHA256")
    p = safe(root, ref["path"])
    need(digest(p) == ref["sha256"], f"hash mismatch: {p}")
    if "bytes" in ref:
        need(type(ref["bytes"]) is int and p.stat().st_size == ref["bytes"], f"size mismatch: {p}")
    return p


def rooted(roots, ref):
    need(ref.get("root") in roots, "unknown reference root")
    return check_file(roots[ref["root"]], ref)


def descendants(qualification, relative):
    top = safe(qualification, relative, file=False)
    paths = [top] if top.is_file() else sorted(top.rglob("*"))
    need(all(not p.is_symlink() for p in paths), f"symlink descendant: {top}")
    need(all(p.is_file() or p.is_dir() for p in paths), "unsupported descendant")
    return [
        {"path": p.relative_to(qualification).as_posix(), "type": "file", "sha256": digest(p), "bytes": p.stat().st_size}
        if p.is_file()
        else {"path": p.relative_to(qualification).as_posix(), "type": "directory"}
        for p in paths
    ]


def normalized(relative):
    need(isinstance(relative, str), "path string required")
    rel = Path(relative)
    need(
        relative == rel.as_posix() and not rel.is_absolute() and rel.parts and ".." not in rel.parts and "." not in rel.parts,
        "unsafe catalog path",
    )
    return relative


def identity(ref):
    need(isinstance(ref, dict) and isinstance(ref.get("sha256"), str) and SHA.fullmatch(ref["sha256"]), "invalid catalog reference")
    return {"path": normalized(ref.get("path")), "sha256": ref["sha256"]}


def interval(value):
    need(
        isinstance(value, list) and len(value) == 2 and all(type(n) is int and n > 0 for n in value) and value[0] <= value[1],
        "finite positive interval required",
    )
    return value


def load_contract(roots, contract_path):
    path = ordinary_absolute(contract_path)
    need(path.is_relative_to(roots["W"]), "contract outside work root")
    contract = read_json(path)
    need(contract.get("schema") == "bac-checkpoint-selection-contract-v1", "contract schema mismatch")
    for key in ("checkpoint_id", "series"):
        need(
            isinstance(contract.get(key), str) and re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", contract[key]),
            "unsafe checkpoint/series identifier",
        )
    need(contract["checkpoint_id"].startswith(contract["series"] + "-"), "checkpoint series mismatch")
    interval([contract.get("interval_start"), contract.get("terminal_round")])
    need(isinstance(contract.get("required_components"), list), "required component list missing")
    keys = []
    for ref in contract["required_components"]:
        rooted(roots, ref)
        need(TREE.fullmatch(ref.get("candidate_tree", "")) and ref.get("scope"), "required component scope/identity missing")
        keys.append((ref["root"], ref["path"]))
    need(len(keys) == len(set(keys)), "duplicate required component")
    bound = {"root": "W", "path": path.relative_to(roots["W"]).as_posix(), "sha256": digest(path), "bytes": path.stat().st_size}
    return contract, bound


def _lookup(roots, contract, chain_path):
    root = roots["R"]
    inventory_path = rooted(roots, contract["baseline_inventory"])
    inventory = read_json(inventory_path)
    need(
        inventory.get("schema") == "bac-evidence-inventory-v1" and inventory.get("metrics", {}).get("integrity_failures") == 0,
        "invalid baseline inventory",
    )
    chain = read_json(ordinary_absolute(chain_path))
    catalog = contract.get("catalog")
    need(isinstance(catalog, list) and catalog, "ordered publication catalog required")
    entries = chain.get("entries")
    need(isinstance(entries, list) and len(entries) > len(catalog), "current chain predecessor mismatch")
    suffix = entries[-len(catalog) :]
    anchor = entries[-len(catalog) - 1]
    previous = identity(anchor.get("manifest"))
    last_round = anchor.get("round")
    need(type(last_round) is int and last_round > 0, "baseline terminal round missing")
    lookup, path_hashes = {}, {}
    for sha, row in inventory["objects"].items():
        need(
            SHA.fullmatch(sha)
            and type(row.get("bytes")) is int
            and row["bytes"] >= 0
            and isinstance(row.get("paths"), list)
            and row["paths"],
            "bad baseline object",
        )
        for path in row["paths"]:
            normalized(path)
            need(path not in path_hashes or path_hashes[path] == (sha, row["bytes"]), "baseline path collision")
            path_hashes[path] = (sha, row["bytes"])
            lookup.setdefault(sha, []).append((path, row["bytes"]))
    need(previous["sha256"] in lookup and any(p == previous["path"] for p, _ in lookup[previous["sha256"]]), "baseline predecessor absent")
    check_file(root, previous)
    prior_plan, seen = None, set()
    for item, entry in zip(catalog, suffix):
        name = item.get("checkpoint_id")
        need(
            isinstance(name, str)
            and re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", name)
            and name.startswith(contract["series"] + "-")
            and name not in seen,
            "duplicate or invalid catalog checkpoint",
        )
        seen.add(name)
        mref, pref = identity(item.get("manifest")), identity(item.get("selection_plan"))
        need(
            mref["path"] == PREFIX + name + ".json" and pref["path"] == PREFIX + name + "/selection-plan.json",
            "catalog publication path mismatch",
        )
        m = read_json(check_file(root, item["manifest"]))
        p = read_json(check_file(root, item["selection_plan"]))
        need(
            entry.get("id") == name
            and identity(entry.get("manifest")) == mref
            and identity(entry.get("previous_record")) == previous
            and identity(entry.get("selection_plan")) == pref,
            "catalog order or chain link mismatch",
        )
        bounds = interval(item.get("interval"))
        need(bounds[0] == last_round + 1 and entry.get("round") == bounds[1], "catalog interval gap or overlap")
        need(identity(m.get("selection_plan")) == pref, "manifest plan link mismatch")
        check_file(root, m["selection_plan"])
        need(
            p.get("status") == "READY FOR ROOT PUBLICATION CHECKS" and p.get("inventory_sha256") == digest(inventory_path),
            "catalog plan status or baseline mismatch",
        )
        need(identity(p.get("previous_checkpoint")) == previous, "catalog plan predecessor mismatch")
        fmt = item.get("format")
        if fmt == "wip13-artifacts-v1":
            need("schema" not in m and p.get("schema") == "bac-wip13-delta-plan-v1" and prior_plan is None, "historical format mismatch")
            need(identity(m.get("predecessor")) == previous, "historical predecessor mismatch")
            artifacts = m.get("artifacts")
            need(
                isinstance(artifacts, dict) and set(artifacts) == {row["path"] for row in p["objects"].values()},
                "historical object path set mismatch",
            )
            for sha, row in p["objects"].items():
                need(
                    artifacts[row["path"]].get("sha256") == sha
                    and all(artifacts[row["path"]].get(k) == row[k] for k in ("bytes", "action")),
                    "historical object disagreement",
                )
        elif fmt in {"incremental-v2", "checkpoint-publication-v1"}:
            neutral = fmt == "checkpoint-publication-v1"
            need(
                m.get("schema") == ("bac-checkpoint-publication-v1" if neutral else "bac-incremental-checkpoint-evidence-v2")
                and p.get("schema") == ("bac-checkpoint-selection-plan-v1" if neutral else "bac-wip14-delta-plan-v1"),
                "historical format mismatch",
            )
            need(
                identity(m.get("previous_record")) == previous and m.get("objects") == p.get("objects"),
                "manifest object or predecessor disagreement",
            )
            need(m.get("interval") == bounds and p.get("interval") == bounds and m.get("round") == bounds[1], "published interval mismatch")
            need(
                prior_plan is not None and identity(p.get("previous_selection_plan" if neutral else "wip13_selection_plan")) == prior_plan,
                "prior plan link mismatch",
            )
            if neutral:
                need(
                    m.get("checkpoint_id") == p.get("checkpoint_id") == name and m.get("series") == p.get("series") == contract["series"],
                    "publication identity mismatch",
                )
                for key in (
                    "contract",
                    "catalog",
                    "required_components",
                    "review_subject",
                    "candidate_manifest",
                    "receipt",
                    "inputs",
                    "base_commit",
                    "candidate_tree",
                    "execution_subtrees",
                ):
                    need(key in p and m.get(key) == p[key], "publication binding mismatch: " + key)
                need(p["catalog"] == catalog[: len(seen) - 1], "publication catalog prefix mismatch")
        else:
            raise ValueError("unsupported catalog format")
        need(isinstance(p.get("objects"), dict), "catalog objects missing")
        for sha, row in p["objects"].items():
            path, size = normalized(row.get("path")), row.get("bytes")
            need(SHA.fullmatch(sha) and path.startswith(PREFIX) and type(size) is int and size >= 0, "bad catalog object")
            if row.get("action") == "copy-new":
                need(
                    path.startswith(PREFIX + name + "/") and not path.endswith(".py") and path not in path_hashes,
                    "new catalog object escaped or collided",
                )
                need(all(old_size == size for _, old_size in lookup.get(sha, [])), "catalog hash size disagreement")
                lookup.setdefault(sha, []).append((path, size))
                path_hashes[path] = (sha, size)
            else:
                need(row.get("action") == "reference-existing" and (path, size) in lookup.get(sha, []), "catalog reuse disagreement")
        previous, prior_plan, last_round = mref, pref, bounds[1]
    need(identity(chain.get("current_checkpoint")) == previous, "current chain pointer mismatch")
    need(contract["interval_start"] == last_round + 1, "checkpoint interval gap or overlap")
    need(contract["checkpoint_id"] not in {e.get("id") for e in entries}, "checkpoint collision")
    output_path(root, PREFIX + contract["checkpoint_id"] + ".json")
    output_path(root, PREFIX + contract["checkpoint_id"] + "/selection-plan.json")
    return lookup, previous, prior_plan, digest(chain_path), digest(inventory_path)


def receipt_refs(receipt):
    if receipt.get("review_subject"):
        yield receipt["review_subject"]
    for group in ("component_receipts", "reviews", "documents", "dependencies"):
        for ref in receipt.get(group, []):
            yield ref
            if group == "reviews":
                if ref.get("independence_evidence"):
                    yield ref["independence_evidence"]
                yield from ref.get("reviewed_subject", [])
    for check in receipt.get("attempt_index", []):
        yield from check.get("required_dependencies", [])
        for child in check.get("expected_children", []):
            if child.get("witness"):
                yield child["witness"]
        for attempt in check.get("attempts", []):
            yield {"root": "W", **attempt["candidate_manifest"]}
            if attempt.get("record"):
                yield attempt["record"]
            yield from attempt.get("process_custody", [])
            yield from attempt.get("log_paths", [])
            if attempt.get("result"):
                yield attempt["result"]
            if attempt.get("verifier"):
                yield attempt["verifier"]


def validate_receipt(receipt, roots, terminal_path, selected_entries, contract, contract_ref):
    need(receipt.get("schema") == "bac-checkpoint-terminal-receipt-v1", "receipt schema mismatch")
    for key in ("checkpoint_id", "series", "interval_start", "terminal_round"):
        need(
            receipt.get(key) == contract[key] and type(receipt.get(key)) is type(contract[key]),
            "receipt contract identity/interval mismatch",
        )
    need(receipt.get("contract") == contract_ref, "receipt contract reference mismatch")
    need(receipt.get("component_receipts") == contract["required_components"], "required component coverage mismatch")
    start = contract["interval_start"]
    pattern = re.escape(contract["series"]) + r"-r(\d+)(?:-|$).*"
    need(receipt.get("status") == "SEALED FOR EVIDENCE SELECTION", "final receipt incomplete or draft")
    need(
        TREE.fullmatch(receipt.get("base_commit", "")) and TREE.fullmatch(receipt.get("candidate_tree", "")),
        "invalid terminal source identity",
    )
    subtrees = receipt.get("execution_subtrees", {})
    need(
        set(subtrees) == {"src", "tests", "configs", "scripts", ".defaults-ratchet"} and all(TREE.fullmatch(x) for x in subtrees.values()),
        "execution subtrees missing",
    )
    candidate = check_file(roots["W"], receipt["candidate_manifest"])
    need(receipt.get("review_subject", {}).get("root") == "W", "frozen review subject required")
    subject = rooted(roots, receipt["review_subject"])
    subject_data = read_json(subject)
    need(subject_data.get("contract") == contract_ref, "frozen subject contract mismatch")
    need(subject_data.get("candidate_tree") == receipt["candidate_tree"], "frozen subject candidate mismatch")
    cm = read_json(candidate)
    need(
        (cm.get("base_commit"), cm.get("candidate_tree")) == (receipt["base_commit"], receipt["candidate_tree"]),
        "terminal manifest identity mismatch",
    )
    need(
        receipt.get("package_accounting")
        and sum(receipt["package_accounting"].get(k, -1000) for k in ("qualified", "remaining"))
        == receipt["package_accounting"].get("total"),
        "package accounting invalid",
    )
    entries = receipt.get("interval_entries")
    need(isinstance(entries, list) and entries, "interval entries required")
    declared = {}
    for entry in entries:
        name = entry.get("path", "")
        need(
            name not in declared and name in selected_entries and entry.get("round") in range(start, receipt["terminal_round"] + 1),
            "interval entry mismatch",
        )
        need(re.fullmatch(pattern, name) and int(re.match(pattern, name).group(1)) == entry["round"], "entry round mismatch")
        need(entry.get("kind") in {"attempt", "support"} and entry.get("status") in STATUSES, "entry role/status required")
        declared[name] = entry
    need(set(declared) == selected_entries, "finite interval membership changed")
    need({e["round"] for e in entries} == set(range(start, receipt["terminal_round"] + 1)), "missing round evidence")
    attempts = receipt.get("attempt_index")
    need(isinstance(attempts, list) and attempts, "attempt index required")
    covered = set()
    top_statuses = {}
    top_records = {}
    record_identities = set()
    identities = set()
    for check in attempts:
        need(
            check.get("check")
            and check.get("check_kind") in {"runtime", "static", "collection", "capture", "preflight", "diagnostic"}
            and check.get("status") in STATUSES
            and isinstance(check.get("attempts"), list)
            and check["attempts"],
            "check record incomplete",
        )
        ids = set()
        for a in check["attempts"]:
            name = a.get("path", "")
            need(name in declared and declared[name]["kind"] == "attempt", "attempt not in interval")
            need(a.get("id") and a["id"] not in ids and a.get("record_id"), "duplicate or unidentified attempt")
            record_identity = (name, a["record_id"])
            need(record_identity not in record_identities, "duplicate semantic record ID")
            record_identities.add(record_identity)
            ids.add(a["id"])
            covered.add(name)
            need(a.get("status") in STATUSES and a["status"] != "MIXED", "attempt status invalid")
            top_statuses.setdefault(name, set()).add(a["status"])
            top_records.setdefault(name, []).append(a)
            if a.get("record"):
                need(a["record"].get("root") == "Q", "semantic record must be qualification evidence")
                rooted(roots, a["record"])
            need(TREE.fullmatch(a.get("base_commit", "")) and TREE.fullmatch(a.get("candidate_tree", "")), "attempt source identity absent")
            manifest = check_file(roots["W"], a["candidate_manifest"])
            m = read_json(manifest)
            need(
                (m.get("base_commit"), m.get("candidate_tree")) == (a["base_commit"], a["candidate_tree"]),
                "attempt manifest identity mismatch",
            )
            identity = (a["candidate_tree"], check["check"], a["id"])
            need(identity not in identities, "duplicate source/check/attempt")
            identities.add(identity)
            observed = descendants(roots["Q"], name)
            need(a.get("descendants") == observed, f"attempt descendant set changed: {name}")
            if a["status"] == "UNRUN":
                need(
                    a.get("unrun_reason")
                    and all(a.get(field) is None for field in ("exit_code", "started_at", "ended_at", "counts", "duration_seconds")),
                    "unrun cannot claim execution",
                )
            else:
                missing = any(a.get(field) is None for field in ("command", "started_at", "ended_at", "exit_code", "counts"))
                need(not missing or a.get("custody_unavailable_reason"), "unavailable execution fields need explicit reason")
                if a["status"] == "PASSED":
                    need(a.get("exit_code") == 0, "passing attempt result invalid")
                if check.get("qualifying") and a["id"] == check.get("terminal_attempt"):
                    complete = (
                        a.get("command")
                        and a.get("exit_code") == 0
                        and isinstance(a.get("counts"), dict)
                        and type(a["counts"].get("passed")) is int
                        and a["counts"]["passed"] > 0
                    )
                    duration = a.get("duration_seconds")
                    timed = (a.get("started_at") is not None and a.get("ended_at") is not None) or (
                        a.get("started_at") is None and a.get("ended_at") is None and a.get("absolute_time_unavailable_reason")
                    )
                    need(
                        check["check_kind"] == "runtime"
                        and a["status"] == "PASSED"
                        and complete
                        and type(duration) in (int, float)
                        and math.isfinite(duration)
                        and duration > 0
                        and timed,
                        "qualifying runtime attempt incomplete",
                    )
            need(
                a.get("environment") is not None and a.get("hardware") is not None and isinstance(a.get("process_custody"), list),
                "environment/process custody missing",
            )
            need(
                all(ref.get("role") in {"controller", "worker", "child", "import_thread_debug"} for ref in a["process_custody"]),
                "process custody role missing",
            )
            if check.get("qualifying") and a["id"] == check.get("terminal_attempt"):
                roles = {ref["role"] for ref in a["process_custody"]}
                need(
                    {"controller", "import_thread_debug"} <= roles and a.get("result") and a.get("log_paths"),
                    "passing attempt custody incomplete",
                )
                worker_paths = {ref.get("root", "") + "/" + ref.get("path", "") for ref in a["process_custody"] if ref["role"] == "worker"}
                topology, count = a.get("process_topology"), a.get("actual_worker_count")
                need(
                    (topology == "single_process" and type(count) is int and count == 0 and not worker_paths)
                    or (topology == "xdist" and type(count) is int and count > 0 and len(worker_paths) == count),
                    "runtime worker topology mismatch",
                )
            elif a["status"] != "UNRUN" and not a["process_custody"]:
                need(a.get("custody_unavailable_reason"), "historical missing custody must be explicit")
            for ref in a["process_custody"] + a.get("log_paths", []):
                rooted(roots, ref)
            if a.get("result"):
                result = rooted(roots, a["result"])
                if result.suffix == ".json":
                    record = read_json(result)
                    need(record.get("candidate_tree", a["candidate_tree"]) == a["candidate_tree"], "result source identity mismatch")
                    if "exit_code" in record:
                        need(record["exit_code"] == a.get("exit_code"), "result exit mismatch")
                    if "counts" in record:
                        need(record["counts"] == a.get("counts"), "result counts mismatch")
                    if "status" in record:
                        need(record["status"] == a["status"], "result status mismatch")
                    if "seconds" in record:
                        need(record["seconds"] == a.get("duration_seconds"), "result duration mismatch")
                    if "command" in record:
                        need(record["command"] == a.get("command"), "result command mismatch")
                    if "base_commit" in record:
                        need(record["base_commit"] == a["base_commit"], "result base commit mismatch")
                    if "manifest_sha256" in record:
                        need(record["manifest_sha256"] == a["candidate_manifest"]["sha256"], "result manifest mismatch")
            if a.get("verifier"):
                rooted(roots, a["verifier"])
            elif a["status"] == "PASSED":
                need(not check.get("qualifying") and a.get("verifier_unavailable_reason"), "passing attempt missing verifier")
        need(check.get("terminal_attempt") in ids, "orphan terminal attempt pointer")
        need(
            any(a["id"] == check["terminal_attempt"] and a["status"] == check["status"] for a in check["attempts"]),
            "terminal status disagreement",
        )
        for child in check.get("expected_children", []):
            need(child.get("id") and child.get("status") in {"EXECUTED", "UNRUN"}, "child status missing")
            if child["status"] == "EXECUTED":
                witness = rooted(roots, child["witness"])
                need(child.get("attempt_id") in ids, "child attempt pointer mismatch")
                expected_tree = next(a["candidate_tree"] for a in check["attempts"] if a["id"] == child["attempt_id"])
                if check.get("qualifying"):
                    need(child["attempt_id"] == check["terminal_attempt"], "qualifying child must bind terminal attempt")
                    need(child.get("candidate_tree") == expected_tree, "qualifying child source mismatch")
                else:
                    need(child.get("candidate_tree") == expected_tree, "child source mismatch")
                if witness.suffix == ".json":
                    witness_data = read_json(witness)
                    need(witness_data.get("candidate_tree") == child["candidate_tree"], "child witness source mismatch")
                    if "attempt_id" in witness_data:
                        need(witness_data["attempt_id"] == child["attempt_id"], "child witness attempt mismatch")
            else:
                need(child.get("reason") and not child.get("witness"), "unrun child cannot satisfy witness")
        if check.get("qualifying"):
            need(
                check["status"] == "PASSED" and all(x.get("status") == "EXECUTED" for x in check.get("expected_children", [])),
                "unrun child or check cannot satisfy qualification",
            )
        for ref in check.get("required_dependencies", []):
            rooted(roots, ref)
    need(covered == {n for n, e in declared.items() if e["kind"] == "attempt"}, "unindexed attempts")
    for name, statuses in top_statuses.items():
        expected = "MIXED" if len(statuses) > 1 else next(iter(statuses))
        need(declared[name]["status"] == expected, "top-level attempt status mismatch")
        if len(top_records[name]) > 1:
            need(all(a.get("record") for a in top_records[name]), "shared attempt directory needs explicit result records")
            need(
                all(a["record"].get("path", "").startswith(name + "/") for a in top_records[name]),
                "shared record outside declared directory",
            )
            refs = [(a["record"].get("path"), a["record"].get("sha256")) for a in top_records[name]]
            need(len(set(refs)) == len(refs), "duplicate shared authoritative record")
            need(all(a["status"] == "UNRUN" or a.get("result") for a in top_records[name]), "shared executed record missing result")
            need(
                all(
                    not a.get("result")
                    or (a["result"].get("root"), a["result"].get("path"), a["result"].get("sha256"))
                    == (a["record"].get("root"), a["record"].get("path"), a["record"].get("sha256"))
                    for a in top_records[name]
                ),
                "shared record/result disagreement",
            )
    for ref in receipt.get("component_receipts", []):
        component = rooted(roots, ref)
        need(TREE.fullmatch(ref.get("candidate_tree", "")) and ref.get("scope"), "component scope/identity missing")
        if component.suffix == ".json":
            need(read_json(component).get("candidate_tree") == ref["candidate_tree"], "component receipt source mismatch")
    reviews = receipt.get("reviews")
    need(isinstance(reviews, list) and any(r.get("role") == "terminal" for r in reviews), "terminal review missing")
    for review in reviews:
        rooted(roots, review)
        need(
            review.get("reviewer")
            and review.get("producer")
            and review["reviewer"] != review["producer"]
            and review.get("independent") is True,
            "review independence missing",
        )
        need(review.get("independence_evidence"), "review independence evidence missing")
        independence = rooted(roots, review["independence_evidence"])
        if independence.suffix == ".json":
            separation = read_json(independence)
            need(all(separation.get(k) == review[k] for k in ("reviewer", "producer")), "review independence identity mismatch")
        need(review.get("scope") and review.get("disposition") and review.get("reviewed_subject"), "review subject/scope missing")
        subjects = review["reviewed_subject"]
        need(isinstance(subjects, list) and subjects, "review subject list missing")
        for ref in subjects:
            rooted(roots, ref)
        if review["role"] == "terminal":
            need(
                any(
                    ref.get("root") == "W"
                    and ref.get("path") == receipt["candidate_manifest"]["path"]
                    and ref.get("sha256") == receipt["candidate_manifest"]["sha256"]
                    for ref in subjects
                ),
                "terminal review subject mismatch",
            )
            need(
                any(
                    ref.get("root") == "W"
                    and ref.get("path") == receipt["review_subject"]["path"]
                    and ref.get("sha256") == receipt["review_subject"]["sha256"]
                    for ref in subjects
                ),
                "frozen qualification review subject mismatch",
            )
    for ref in receipt.get("documents", []):
        rooted(roots, ref)
    known_checks = {check["check"] for check in attempts}
    need(len(known_checks) == len(attempts), "duplicate check ID")
    dependencies = receipt.get("dependencies", [])
    for check in attempts:
        for local in check.get("required_dependencies", []):
            need(
                any(
                    check["check"] in global_ref.get("required_by", [])
                    and all(local.get(k) == global_ref.get(k) for k in ("root", "path", "sha256"))
                    for global_ref in dependencies
                ),
                "required helper missing from named closure",
            )
    for ref in dependencies:
        rooted(roots, ref)
        need(ref.get("role") and ref.get("required_by") and set(ref["required_by"]) <= known_checks, "dependency closure missing")
    need(receipt.get("required_next") and receipt.get("scope"), "gaps/scope missing")
    need(terminal_path == candidate, "terminal manifest path mismatch")


def plan(root, work, qualification, contract_path, chain_path, receipt_path, *, draft=False):
    roots = {"R": checked_root(root), "W": checked_root(work), "Q": checked_root(qualification)}
    contract, contract_ref = load_contract(roots, contract_path)
    chain_path = Path(chain_path).absolute()
    need(chain_path == roots["R"] / PREFIX / "checkpoint-chain.json", "chain path mismatch")
    lookup, predecessor, prior_plan, chain_sha, inventory_sha = _lookup(roots, contract, chain_path)
    receipt_path = Path(receipt_path).absolute()
    need(receipt_path.is_relative_to(roots["W"]), "receipt outside work root")
    receipt = read_json(safe(roots["W"], receipt_path.relative_to(roots["W"])))
    start, terminal = contract["interval_start"], contract["terminal_round"]
    pattern = re.escape(contract["series"]) + r"-r(\d+)(?:-.*)?"
    tops = {
        p.name: p
        for p in roots["Q"].iterdir()
        if re.fullmatch(pattern, p.name) and start <= int(re.match(pattern, p.name).group(1)) <= terminal
    }
    need(tops, "empty interval")
    if not draft:
        validate_receipt(
            receipt, roots, safe(roots["W"], f"{contract['series']}/r{terminal}-candidate.json"), set(tops), contract, contract_ref
        )
    selected = {}

    def add(p, logical):
        need(p.is_file() and not p.is_symlink(), f"not ordinary input: {p}")
        need(logical not in selected or selected[logical] == p, f"logical destination collision: {logical}")
        selected[logical] = p

    interval_inventory = {name: descendants(roots["Q"], name) for name in sorted(tops)}
    for name, records in interval_inventory.items():
        for row in records:
            if row["type"] == "file":
                add(safe(roots["Q"], row["path"]), "qualification/" + row["path"])
    for n in range(start, terminal + 1):
        for suffix in ("candidate.json", "fixture-resource-preflight.json"):
            rel = f"{contract['series']}/r{n}-{suffix}"
            add(safe(roots["W"], rel), "historical-candidates/" + rel.replace("/", "-"))
    add(receipt_path, "checkpoint-receipt.json")
    add(rooted(roots, contract_ref), "checkpoint-contract.json")
    for ref in receipt_refs(receipt):
        p = rooted(roots, ref)
        name = ref["path"]
        if p.suffix == ".py":
            name += ".txt"
        add(p, f"named/{ref['root']}/{name}")
    objects, inputs, selected_paths = {}, [], {}
    for logical, p in sorted(selected.items()):
        sha, size = digest(p), p.stat().st_size
        need(logical not in selected_paths, "logical alias collision")
        selected_paths[logical] = sha
        inputs.append({"original": str(p), "logical_path": logical, "sha256": sha, "bytes": size})
        if sha in objects:
            continue
        matches = sorted(set(lookup.get(sha, [])))
        if matches:
            path, expected_size = matches[0]
            need(path.startswith(PREFIX) and expected_size == size, "reuse size mismatch")
            check_file(roots["R"], {"path": path, "sha256": sha, "bytes": size})
            objects[sha] = {"action": "reference-existing", "path": path, "bytes": size}
        else:
            destination = PREFIX + contract["checkpoint_id"] + "/" + logical
            need(not destination.endswith(".py"), "executable Python snapshot")
            output_path(roots["R"], destination)
            objects[sha] = {"action": "copy-new", "path": destination, "bytes": size, "source": str(p)}
    return {
        "schema": "bac-checkpoint-selection-plan-v1",
        "checkpoint_id": contract["checkpoint_id"],
        "series": contract["series"],
        "contract": contract_ref,
        "catalog": contract["catalog"],
        "required_components": contract["required_components"],
        "review_subject": receipt.get("review_subject"),
        "candidate_manifest": receipt.get("candidate_manifest"),
        "status": "DRAFT PLAN ONLY" if draft else "READY FOR ROOT PUBLICATION CHECKS",
        "authority": "Integrity and selection only; no qualification or publication approval",
        "interval": [start, terminal],
        "interval_inventory": interval_inventory,
        "receipt": {"original": str(receipt_path), "sha256": digest(receipt_path)},
        "inventory_sha256": inventory_sha,
        "previous_checkpoint": predecessor,
        "previous_selection_plan": prior_plan,
        "chain": {"path": chain_path.relative_to(roots["R"]).as_posix(), "sha256": chain_sha},
        "candidate_tree": receipt.get("candidate_tree"),
        "base_commit": receipt.get("base_commit"),
        "execution_subtrees": receipt.get("execution_subtrees"),
        "inputs": inputs,
        "objects": objects,
        "metrics": {
            "input_paths": len(inputs),
            "unique_objects": len(objects),
            "new_objects": sum(v["action"] == "copy-new" for v in objects.values()),
            "reused_objects": sum(v["action"] == "reference-existing" for v in objects.values()),
        },
    }


def assemble(root, work, qualification, contract_path, chain_path, plan_path, report_path):
    root = checked_root(root)
    plan_path = ordinary_absolute(plan_path)
    report_path = exclusive_absolute(report_path)
    published = read_json(plan_path)
    need(
        published.get("schema") == "bac-checkpoint-selection-plan-v1" and published.get("status") == "READY FOR ROOT PUBLICATION CHECKS",
        "draft or invalid plan",
    )
    fresh = plan(root, work, qualification, contract_path, chain_path, published["receipt"]["original"])
    need(fresh == published, "plan inputs, membership, chain or objects changed")
    seen = set()
    for sha, row in published["objects"].items():
        need(SHA.fullmatch(sha) and row["path"] not in seen, "inconsistent plan object mapping")
        seen.add(row["path"])
        if row["action"] == "reference-existing":
            check_file(root, {"path": row["path"], "sha256": sha, "bytes": row["bytes"]})
        else:
            need(row["action"] == "copy-new" and row["path"].startswith(PREFIX + published["checkpoint_id"] + "/"), "invalid copy mapping")
            output_path(root, row["path"])
            source = ordinary_absolute(row["source"])
            need(source.stat().st_size == row["bytes"] and digest(source) == sha, "copy source changed")
    for row in published["inputs"]:
        source = ordinary_absolute(row["original"])
        need(source.stat().st_size == row["bytes"] and digest(source) == row["sha256"], "input changed")
    copied = []
    for sha, row in published["objects"].items():
        if row["action"] != "copy-new":
            continue
        dest = output_path(root, row["path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Path(row["source"]).open("rb") as src, dest.open("xb") as out:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                out.write(block)
        check_file(root, {"path": row["path"], "sha256": sha, "bytes": row["bytes"]})
        copied.append(row["path"])
    result = {
        "schema": "bac-checkpoint-assembly-proposal-v1",
        **{
            key: published[key]
            for key in (
                "checkpoint_id",
                "series",
                "interval",
                "contract",
                "catalog",
                "required_components",
                "review_subject",
                "candidate_manifest",
                "base_commit",
                "previous_selection_plan",
            )
        },
        "status": "INCOMPLETE PUBLICATION PROPOSAL; ROOT REVIEW REQUIRED",
        "candidate_tree": published["candidate_tree"],
        "execution_subtrees": published["execution_subtrees"],
        "previous_checkpoint": published["previous_checkpoint"],
        "selection_plan_sha256": digest(plan_path),
        "receipt": published["receipt"],
        "objects": published["objects"],
        "inputs": published["inputs"],
        "copied": copied,
        "chain_prior_sha256": published["chain"]["sha256"],
        "publication_tree": None,
        "navigation_approved": False,
    }
    with report_path.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "assemble"))
    for name in ("root", "work", "qualification", "contract", "chain", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    shared = (args.root, args.work, args.qualification, args.contract, args.chain)
    if args.mode == "plan":
        need(args.receipt is not None and args.plan is None, "plan requires receipt")
        result = plan(*shared, args.receipt, draft=args.draft)
        with exclusive_absolute(args.output).open("x") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
        print(json.dumps({"status": result["status"], **result["metrics"]}))
    else:
        need(args.plan is not None and args.receipt is None and not args.draft, "assemble requires sealed plan")
        result = assemble(*shared, args.plan, args.output)
        print(json.dumps({"status": result["status"], "copied": len(result["copied"])}))


if __name__ == "__main__":
    main()

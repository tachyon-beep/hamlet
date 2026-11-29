"""Positive and counterexample contracts for fresh CUDA measurements and process custody."""

from pathlib import Path

import pytest
import verify_bac_hardware_v1 as v
import verify_cuda_fresh_groups as groups

PHYSICAL = ["GPU-11111111-1111-1111-1111-111111111111", "GPU-22222222-2222-2222-2222-222222222222"]


def phases(names, first):
    result = {}
    for i, name in enumerate(names):
        after, before = i >= first, i > first
        calls = {}
        if after:
            if name in ("first-resolution", "ready-resolution"):
                calls["torch.cuda.device_count"] = 1
            elif name != "warm-setup":
                calls["torch.cuda.synchronize"] = 1
            if not before:
                calls["torch.cuda.init"] = calls["native._cuda_init"] = 1
        core_step = name in ("first-resolution", "ready-resolution")
        replay_step = after and not core_step and name != "warm-setup"
        completed = [1] if replay_step else []
        if completed:
            calls["native._cuda_synchronize"] = 1
        resolutions = [dict(selector="cuda:1", result=1, initialized=True, count=2)] if after and (core_step or replay_step) else []
        if name == "sample":
            resolutions *= 2
        result[name] = dict(
            completed=completed,
            resolutions=resolutions,
            start_ns=10 + 3 * i,
            end_ns=11 + 3 * i,
            initialized_before=before,
            initialized_after=after,
            cuda_calls=calls,
        )
    return result


def core(warm):
    order = (["warm-setup"] if warm else []) + ["first-resolution", "ready-resolution"]
    keys = ["python", "numpy", "cpu"] + (["cuda:0", "cuda:1"] if warm else [])
    states = {k: "b" * 64 for k in keys}
    draws = {k: (0.25 if k in ("python", "numpy") else [0.25] * 6) for k in keys}
    delta = int(not warm)
    details = dict(
        phases=phases(order, 0),
        prior_currency=0,
        after_first_currency=delta,
        before_second_currency=2,
        after_second_currency=2,
        prior_operation_revision=1,
        after_first_revision=1,
        before_second_revision=3,
        after_second_revision=3,
        before=dict(states),
        after=dict(states),
        expected_continuations=draws,
        actual_continuations=dict(draws),
        first_currency_delta=delta,
        first_operation_revision_delta=0,
        second_token_valid=True,
        existing_cuda_state_at_entry=warm,
        device_uuids=[x[4:] for x in PHYSICAL],
    )
    if not warm:
        details["first_token_refusal"] = "stale preparation"
    return details


@pytest.mark.parametrize("warm", [False, True])
def test_core_resolution_and_ready_control(warm):
    v.fresh_h2(core(warm), warm, PHYSICAL, 4, 100)


@pytest.mark.parametrize(
    "fault",
    [
        "missing-warm",
        "first-reinitialized",
        "ready-reinitialized",
        "no-inventory",
        "wrong-state",
        "wrong-draw",
        "truncated-draw",
        "swapped-device",
        "currency",
        "operation-revision",
        "bool-counter",
        "invalid-token",
        "time",
    ],
)
def test_bad_core_observation(fault):
    d = core(True)
    if fault == "missing-warm":
        del d["phases"]["warm-setup"]
    elif fault == "first-reinitialized":
        d["phases"]["first-resolution"]["cuda_calls"]["torch.cuda.init"] = 1
    elif fault == "ready-reinitialized":
        d["phases"]["ready-resolution"]["initialized_before"] = False
    elif fault == "no-inventory":
        d["phases"]["ready-resolution"]["cuda_calls"] = {}
    elif fault == "wrong-state":
        d["after"]["cuda:1"] = "a" * 64
    elif fault == "wrong-draw":
        d["actual_continuations"]["cuda:0"] = [0.75] * 6
    elif fault == "truncated-draw":
        d["expected_continuations"]["cpu"] = d["actual_continuations"]["cpu"] = []
    elif fault == "swapped-device":
        d["device_uuids"].reverse()
    elif fault == "currency":
        d["after_second_currency"] += 1
    elif fault == "operation-revision":
        d["after_first_revision"] += 1
    elif fault == "bool-counter":
        d["first_currency_delta"] = False
    elif fault == "invalid-token":
        d["second_token_valid"] = False
    elif fault == "time":
        d["phases"]["ready-resolution"]["start_ns"] = 9
    with pytest.raises(ValueError):
        v.fresh_h2(d, True, PHYSICAL, 4, 100)


def test_cold_requires_stale_token_and_bootstrap():
    d = core(False)
    del d["first_token_refusal"]
    with pytest.raises(ValueError):
        v.fresh_h2(d, False, PHYSICAL, 4, 100)


def replay(cuda):
    names = ["cpu-source", "empty-owner", "prepare", "install", "sample"]
    dev = "cuda:1" if cuda else "cpu"
    d = dict(
        phases=phases(names, 2 if cuda else 5),
        installed=v.replay_fixture_storage("sequence-per", dev),
        sample=v.replay_fixture_sample("sequence-per", dev, (1, 2)),
    )
    if cuda:
        d["device_uuid"] = PHYSICAL[1][4:]
    return d


@pytest.mark.parametrize("selector", ["cpu", "cuda:1"])
def test_cpu_archive_prepare_and_real_device_prepare(selector):
    v.fresh_h1(replay(selector != "cpu"), "sequence-per", selector, "prepare", PHYSICAL, 4, 100)


@pytest.mark.parametrize("fault", ["prior-init", "empty-call", "missing-sync", "bad-storage", "bad-sample", "bad-mask", "different-gpu"])
def test_bad_replay(fault):
    d = replay(True)
    if fault == "prior-init":
        d["phases"]["empty-owner"]["initialized_after"] = True
    elif fault == "empty-call":
        d["phases"]["empty-owner"]["cuda_calls"] = {"torch.cuda.device_count": 1}
    elif fault == "missing-sync":
        d["phases"]["install"]["cuda_calls"] = {}
    elif fault == "bad-storage":
        d["installed"]["rows"] = [[1.0]]
    elif fault == "bad-sample":
        d["sample"]["device"] = "cuda:0"
    elif fault == "bad-mask":
        d["sample"]["masks"] = [[[1, 1], [1, 1]]]
    elif fault == "different-gpu":
        d["device_uuid"] = PHYSICAL[0][4:]
    with pytest.raises(ValueError):
        v.fresh_h1(d, "sequence-per", "cuda:1", "prepare", PHYSICAL, 4, 100)


def transport(tmp, monkeypatch, indexed):
    tag = "dual-flat" if indexed else "flat-cuda-prepare"
    cases = v.INDEXED_CASES if indexed else v.FRESH_CASES
    role = "rng-child" if indexed else "fresh-child"
    case = next(c for c, t in cases.items() if t == tag)

    def ref(name):
        return {"path": str(tmp / name), "bytes": 1, "sha256": "a" * 64}

    spec = ref("spec")
    contract = ref("contract")
    p = ref("parent-start")
    c = ref("child-start")
    e = ref("child-end")
    launch = ref(f"owner-launch-{tag}.json")
    obs = ref(f"{'indexed' if indexed else 'fresh'}-{tag}-observation.json")
    report = ref("report")
    prov = ref("raw")
    parent_id = dict(pid=20, ppid=1, start_identity="100", host="host", boot_id="boot")
    child_id = dict(parent_id, pid=22, ppid=20, start_identity="102")
    par = dict(role="controller", phase="start", identity=parent_id, process_id="parent", monotonic_ns=5)
    child = dict(
        role="work-child",
        role_id=role,
        phase="start",
        identity=child_id,
        process_id="child",
        monotonic_ns=15,
        argv=["/python", "-B", "-P", "-m", "child_cuda_nondefault_rng" if indexed else "child_cuda_fresh_init", tag],
        debug={"provenance": prov},
        parent_identity=[parent_id],
        replacement_of=[],
        cuda_observation="uninitialized",
        torch_observation="work",
    )
    records = {
        v.key(p): par,
        v.key(c): child,
        v.key(e): dict(child, phase="end", monotonic_ns=50, at="2026-01-01T01:00:00Z"),
        v.key(ref("parent-end")): dict(par, phase="end", monotonic_ns=90),
    }
    store = {
        v.key(launch): dict(
            spec=spec,
            case_id=case,
            instance_id=tag,
            owner_contract=contract,
            parent_process=p,
            start_method="spawn",
            child_role_id=role,
            monotonic_ns=9,
        ),
        v.key(obs): dict(launch=launch, child_start=c),
        v.key(prov): dict(context=dict(lifecycle=[launch], parent_start=[p])),
        v.key(report): dict(case_id=case, phase="call", outcome="passed", process=p, at="2026-01-01T01:01:00Z"),
    }
    monkeypatch.setattr(v, "load", lambda r: store[v.key(r)])
    wrapper = dict(
        schema="bac-hardware-cuda-indexed-rng-payload-v1" if indexed else "bac-hardware-cuda-fresh-payload-v1",
        case_id=case,
        tag=tag,
        parent_start=p,
        launch=launch,
        child_start=c,
        child_end=e,
        observation=obs,
        child_pid=22,
        child_birth="102",
        child_exit=0,
        wait_end_ns=60,
    )
    result = dict(inventory=[p, c, e, launch, obs], outcomes=[dict(case_id=case, evidence=[report])])
    return [
        wrapper,
        dict(case_id=case, producer_process=p),
        tag,
        result,
        records,
        dict(interpreter="/python", output=str(tmp)),
        spec,
        contract,
    ], store


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "birth",
        "pid",
        "wrong-parent",
        "wrong-role",
        "namespace",
        "argv",
        "cross-case",
        "reused-launch",
        "fresh-flag",
        "bad-exit",
        "wait",
        "call-before-end",
        "observation-binding",
        "missing-inventory",
    ],
)
@pytest.mark.parametrize("indexed", [False, True])
def test_parent_child_provenance(tmp_path, monkeypatch, fault, indexed):
    args, store = transport(tmp_path, monkeypatch, indexed)
    w, item, tag, result, records, *_ = args
    s = records[v.key(w["child_start"])]
    if fault == "none":
        v.fresh_child_custody(*args)
        return
    if fault == "birth":
        w["child_birth"] = "103"
    elif fault == "pid":
        w["child_pid"] = 20
    elif fault == "wrong-parent":
        s["parent_identity"] = []
    elif fault == "wrong-role":
        s["role"] = "controller"
    elif fault == "namespace":
        w["observation"] = w["launch"]
    elif fault == "argv":
        s["argv"] = ["/python", "-m", "other"]
    elif fault == "cross-case":
        store[v.key(w["launch"])]["case_id"] = "other"
    elif fault == "reused-launch":
        store[v.key(s["debug"]["provenance"])]["context"]["lifecycle"] = []
    elif fault == "fresh-flag":
        s["cuda_observation"] = "initialized"
    elif fault == "bad-exit":
        w["child_exit"] = 1
    elif fault == "wait":
        w["wait_end_ns"] = 30
    elif fault == "call-before-end":
        store[v.key(result["outcomes"][0]["evidence"][0])]["at"] = "2025"
    elif fault == "observation-binding":
        store[v.key(w["observation"])]["child_start"] = w["parent_start"]
    elif fault == "missing-inventory":
        result["inventory"].remove(w["launch"])
    with pytest.raises(ValueError):
        v.fresh_child_custody(*args)


@pytest.mark.parametrize("fault", ["missing", "duplicate"])
def test_aggregate_requires_thirteen_distinct_groups(tmp_path, fault):
    rows = [dict(group=g, spec={}, receipt={}, capture_custody={}) for g in v.FRESH_GROUPS]
    if fault == "missing":
        rows.pop()
    else:
        rows[-1] = rows[0]
    with pytest.raises(ValueError):
        groups.aggregate(rows, tmp_path / "aggregate")
    assert not (tmp_path / "aggregate").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "wrong-host",
        "hardware-unrun",
        "case-replacement",
        "reused-child",
        "overlap",
        "different-tool",
        "different-tree",
        "copied-receipt",
        "missing-separate-allocation",
    ],
)
@pytest.mark.parametrize("indexed", [False, True])
def test_aggregation_reconciles_reverified_jobs(tmp_path, monkeypatch, fault, indexed):
    """Exercise aggregation above a substituted P4 verifier. No hardware claim."""
    records = {}

    def put(name, value):
        ref = {"path": str(tmp_path / name), "sha256": "c" * 64, "bytes": 100}
        records[v.key(ref)] = value
        return ref

    def load(ref, kind=None):
        if v.key(ref) not in records:
            raise ValueError("missing record")
        return records[v.key(ref)]

    monkeypatch.setattr(v, "load", load)
    rows = []
    receipts = {}
    suites = v.INDEXED_GROUPS if indexed else v.FRESH_GROUPS
    for i, (g, cases) in enumerate(suites.items()):
        last = i == len(suites) - 1
        cards = PHYSICAL[1:] if indexed and g.startswith("rng-single-") else PHYSICAL
        devices = [
            {"gpu_uuid": u, "physical_parent_uuid": u, "logical_index": n, "isolation": "physical-exclusive", "mig_uuid": None}
            for n, u in enumerate(cards)
        ]
        first_pid = 50 + i * 3

        def proc(n, pid):
            return dict(
                process_id=str(pid),
                phase="start",
                monotonic_ns=10 * i + n + 1,
                identity=dict(
                    pid=pid,
                    ppid=2 if n == 0 else first_pid,
                    start_identity=str(pid + 11),
                    host="B" if last and fault == "wrong-host" else "A",
                    boot_id="boot",
                ),
            )

        processes = [proc(n, first_pid + n) for n in range(3)]
        if last and fault == "reused-child":
            processes[1] = proc(1, 51)
        if last and fault == "overlap":
            processes[0]["monotonic_ns"] = 5
        starts = [put(g + f"-process{n}", o) for n, o in enumerate(processes)]
        end = put(g + "-end", dict(processes[0], phase="end", monotonic_ns=10 * i + 8))
        result = put(g + "-result", dict(process_records=starts + [end]))
        grant = put(g + "-grant", dict(allocation_grant=put(g + "-allocation", {})))
        freeze = put(g + "-freeze", dict(grant=grant))
        cand = put(
            g + "-candidate",
            dict(head="head", tree="other" if last and fault == "different-tree" else "tree", authorized_root="/product", inventory={}),
        )
        spec = put(
            g + "-spec",
            dict(
                jobs=[dict(id=g, devices=devices)],
                source_freeze=freeze,
                candidate=cand,
                tools=["different" if last and fault == "different-tool" else "transport"],
                dependencies=put(g + "-environment", dict(dependencies=[], interpreter="python")),
            ),
        )
        fresh = put(
            g + "-validator",
            dict(
                validator_id="p4-cuda-nondefault-rng-v1" if indexed else "p4-cuda-fresh-v1",
                cases=cases if not (last and fault == "case-replacement") else ["other"],
                verdict="satisfied",
                producer_processes=starts,
            ),
        )
        classification = put(
            g + "/classification.json",
            dict(
                spec=spec,
                job_id=g,
                overall="satisfied",
                common_custody="satisfied",
                hardware="satisfied",
                test_outcome="successful",
                validator_receipts=[fresh],
            ),
        )
        receipt = dict(
            spec=spec,
            result=result,
            attempt_id=g,
            job_id=g,
            verifier="P4",
            test_outcome="successful",
            custody="satisfied",
            hardware="unrun" if last and fault == "hardware-unrun" else "satisfied",
            reasons=[],
            obligations=[dict(disposition="satisfied", validator_receipt=[fresh])],
            inventory=[fresh, classification],
        )
        receipts[g] = receipt
        original = put(g + "-receipt", receipt if not (last and fault == "copied-receipt") else receipts[next(iter(suites))])
        cap = put(g + "-capture", {})
        if last and fault == "missing-separate-allocation":
            cap = dict(cap, sha256="d" * 64)
        rows.append(dict(group=g, spec=spec, receipt=original, capture_custody=cap))

    def verify(spec, group, output, capture_custody_ref):
        Path(output).write_text("synthetic P4 re-verification transport")
        return receipts[group]

    monkeypatch.setattr(v, "verify", verify)
    if fault == "none":
        ref = groups.verify_paired_groups(rows, tmp_path / "final", indexed=indexed)
        report = __import__("json").loads(Path(ref["path"]).read_bytes())
        assert report["case_count"] == len(suites) * 2 and len(report["groups"]) == len(suites)
    else:
        with pytest.raises(ValueError):
            groups.verify_paired_groups(rows, tmp_path / "final", indexed=indexed)
        assert not (tmp_path / "final" / "fresh-group-verification.json").exists()


@pytest.mark.parametrize(
    "fault", ["none", "short", "bad-order", "other-group", "child-count", "wrong-owner", "child-reuse", "case-overlap", "wrong-validator"]
)
@pytest.mark.parametrize("indexed", [False, True])
def test_paired_job_verdict(tmp_path, monkeypatch, fault, indexed):
    output = tmp_path / "out"
    physical = PHYSICAL
    job = dict(
        id="rng-dual-flat" if indexed else "flat-cpu",
        profile="cuda",
        xdist_workers=0,
        roles=[],
        devices=[],
        cwd=str(tmp_path),
        output=str(output),
        seed={},
    )
    base = dict(replacement_limit=0, intra_op=1, inter_op=1, debug=True, observer="work", cuda_policy="real-work", torch_policy="work")
    job["roles"] = [
        dict(base, id="controller", role="controller", count=1),
        dict(base, id="rng-child" if indexed else "fresh-child", role="work-child", count=2),
    ]
    for i, u in enumerate(physical):
        job["devices"].append(dict(gpu_uuid=u, physical_parent_uuid=u, logical_index=i, mig_uuid=None, isolation="physical-exclusive"))

    owner_name = "owner_cuda_nondefault_rng" if indexed else "owner_cuda_fresh_init"

    def ref(path):
        sha = (
            (v.INDEXED_OWNER_SHA256 if indexed else v.FRESH_OWNER_SHA256)
            if Path(path).name == owner_name + ".py"
            else (v.INDEXED_CHILD_SHA256 if indexed else v.FRESH_CHILD_SHA256)
        )
        return dict(path=str(path), sha256=sha, bytes=1)

    monkeypatch.setattr(v, "ref", ref)
    cases = list((v.INDEXED_GROUPS if indexed else v.FRESH_GROUPS)[job["id"]])
    job["required_collected_ids"] = list(cases)
    contract = dict(roles=job["roles"], witness_schema=ref("schema"))
    ob = dict(
        id="fresh",
        kind="cuda-nondefault-rng" if indexed else "cuda-fresh-initialization",
        contract=ref("contract"),
        required_cases=cases,
        validator=ref("validator"),
        minimum_devices=2,
        evidence_class="real-cuda",
    )
    entry = dict(
        id="p4-cuda-nondefault-rng-v1" if indexed else "p4-cuda-fresh-v1",
        kinds=[ob["kind"]],
        validator=ob["validator"],
        contracts=[ob["contract"]],
        witness_schemas=[contract["witness_schema"]],
        dependencies=[],
    )
    store = {
        v.key(contract["witness_schema"]): {
            "schema": "bac-hardware-cuda-indexed-rng-payload-v1" if indexed else "bac-hardware-cuda-fresh-payload-v1"
        }
    }
    result = dict(exit_code=0, signal=0, inventory=[])
    evidence = []
    for i, c in enumerate(cases):
        tag = (v.INDEXED_CASES if indexed else v.FRESH_CASES)[c]
        pay = ref(output / (("indexed-" if indexed else "fresh-") + tag + "-payload.json"))
        e = ref("e" + str(i))
        evidence.append(e)
        result["inventory"].append(pay)
        store[v.key(e)] = dict(case_id=c, payload=pay, producer_process=ref("parent"), related_attempts=[])
        store[v.key(pay)] = dict(child_start=ref("s" + str(i)), wait_end_ns=4 + 10 * i, i=i)
    monkeypatch.setattr(v, "load", lambda r, kind=None: store[v.key(r)])
    owner = ref(tmp_path / (v.INDEXED_OWNER_PATH if indexed else v.FRESH_OWNER_PATH))
    child = ref(tmp_path / (v.INDEXED_CHILD_PATH if indexed else v.FRESH_CHILD_PATH))

    def custody(w, *unused):
        i = w["i"]
        child_id = "child" + str(0 if fault == "child-reuse" else i)
        return (
            {},
            dict(process_id=child_id),
            dict(imports=[dict(name="__main__", reference=child)]),
            dict(imports=[dict(name=owner_name, reference=owner)]),
            1 + (0 if fault == "case-overlap" else 10 * i),
        )

    monkeypatch.setattr(v, "fresh_child_custody", custody)
    monkeypatch.setattr(v, "validate_indexed_observation" if indexed else "validate_cuda_fresh_observation", lambda *args: None)
    if fault == "short":
        evidence.pop()
    elif fault == "bad-order":
        cases.reverse()
    elif fault == "other-group":
        job["id"] = "per-cpu"
    elif fault == "child-count":
        job["roles"][1]["count"] = 26
    elif fault == "wrong-owner":
        monkeypatch.setattr(v, "INDEXED_OWNER_SHA256" if indexed else "FRESH_OWNER_SHA256", "bad")
        monkeypatch.setattr(v, "ref", lambda path: owner if Path(path).name == "owner_cuda_fresh_init.py" else child)
    elif fault == "wrong-validator":
        entry["id"] = "p4-cuda-switch-v1"

    def check():
        return v.cuda_fresh_validation(ob, contract, evidence, entry, result, {}, ref("spec"), job, {}, 0, [], {"dependencies": []})

    if fault in ("none", "short"):
        assert check()["verdict"] == ("satisfied" if fault == "none" else "unsatisfied")
    else:
        with pytest.raises(ValueError):
            check()

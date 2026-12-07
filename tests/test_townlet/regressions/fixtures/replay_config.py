"""Author replay variants when a test changes a copied pack's learner."""

from pathlib import Path

import yaml

from tests.test_townlet._fixtures.declaration_docs import level_document_path


def with_priority(learner, *, alpha, beta, annealing, sampling_mode):
    replay = learner["replay"]
    if replay["type"].startswith("sequential_"):
        replay["type"] = "sequential_prioritized"
        objective = replay["sequence_objective"]
        if isinstance(objective, str):
            replay["sequence_objective"] = {"type": objective}
            if objective == "window_mean":
                replay["sequence_objective"]["priority_reduction"] = "max_abs"
    else:
        replay["type"] = "prioritized"
    replay.update(priority_alpha=alpha, priority_beta=beta, priority_beta_annealing=annealing, sampling_mode=sampling_mode)


def with_sequences(learner, *, length, sequence_mode, retention_mode, objective):
    learner["update"]["sequence_length"] = length
    replay = learner["replay"]
    replay.update(
        type="sequential_uniform",
        sequence_mode=sequence_mode,
        retention_mode=retention_mode,
        sequence_objective=objective,
    )


def prioritize_level(path: Path, *, alpha, beta, annealing, sampling_mode):
    document = yaml.safe_load(path.read_text())
    with_priority(document["learner"], alpha=alpha, beta=beta, annealing=annealing, sampling_mode=sampling_mode)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def author_recurrent_pack(pack: Path, *, length, sequence_mode, retention_mode, objective):
    """Switch the shared learner and any effective level replacements with the brain."""
    paths = {
        level_document_path(level, "learner.yaml")
        for level in (pack / "levels").iterdir()
        if level.is_dir() and not level.name.startswith(".")
    }
    for path in sorted(paths):
        document = yaml.safe_load(path.read_text())
        with_sequences(document["learner"], length=length, sequence_mode=sequence_mode, retention_mode=retention_mode, objective=objective)
        path.write_text(yaml.safe_dump(document, sort_keys=False))

"""Verify or restore curated BAC working notes; never resume application work."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contained(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes recovery root: {relative}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Restore notes/tools after verifying every source")
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--import-candidate-trees", action="store_true", help="Import archived Git objects; creates no refs or worktrees")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    repo = directory.parents[3]
    manifest = json.loads((directory / "recovery-manifest.json").read_text())
    if manifest["schema"] != "hamlet-curated-hardware-recovery-v1":
        raise ValueError("Unsupported recovery manifest")
    for entry in manifest["files"]:
        source = contained(repo, entry["source"])
        if source.stat().st_size != entry["bytes"] or digest(source) != entry["sha256"]:
            raise ValueError(f"Recovery source mismatch: {source}")
    pack = manifest["candidate_pack"]
    pack_path = contained(repo, pack["path"])
    if pack_path.stat().st_size != pack["bytes"] or digest(pack_path) != pack["sha256"]:
        raise ValueError("Candidate object pack mismatch")
    print(f"Verified {len(manifest['files'])} recovery mappings and the candidate object pack.")
    if args.restore:
        if repo != (args.workspace / "hamlet").resolve():
            raise ValueError("Clone must be at WORKSPACE/hamlet before restoring original paths")
        # Check every existing destination before writing any file.
        pending = []
        for entry in manifest["files"]:
            target = contained(args.workspace, entry["destination"])
            if target.exists():
                if not target.is_file() or digest(target) != entry["sha256"]:
                    raise ValueError(f"Refusing to overwrite different local work: {target}")
            else:
                pending.append((entry, target))
        for entry, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output, contained(repo, entry["source"]).open("rb") as source:
                shutil.copyfileobj(source, output)
            if digest(target) != entry["sha256"]:
                raise ValueError(f"Restored file mismatch: {target}")
        print(f"Restored {len(pending)} missing files; matching existing files were preserved.")
    if args.import_candidate_trees:
        shallow = subprocess.check_output(["git", "rev-parse", "--is-shallow-repository"], cwd=repo, text=True).strip()
        if shallow != "false":
            raise ValueError("Candidate recovery requires a full clone, not a shallow clone")
        with pack_path.open("rb") as source:
            subprocess.run(["git", "index-pack", "--stdin"], cwd=repo, stdin=source, check=True)
        for tree in manifest["candidate_trees"]:
            subprocess.run(["git", "cat-file", "-e", tree + "^{tree}"], cwd=repo, check=True)
        subprocess.run(
            ["git", "rev-list", "--objects", "--missing=error", *manifest["candidate_trees"]],
            cwd=repo,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        print("Historical candidate objects imported; no branch, worktree or checkout created.")
    print("Project remains PAUSED. Wait for John's explicit instruction before implementation or tests.")


if __name__ == "__main__":
    main()

# Security policy

## Supported versions

Townlet is pre-release. Only the latest commit on `main` receives fixes.

## Reporting a vulnerability

Please do not open a public issue. Email <john@foundryside.dev> with `[SECURITY]` in the
subject.

Include what an attacker could do, the affected files or components, and steps to reproduce.
Townlet is maintained by one person, so responses are best-effort. Once a fix is on `main` the
issue will be disclosed in a GitHub security advisory, with credit if you want it.

## Trust boundaries

Townlet is research software meant to run on your own machine. Keep these limits in mind:

- **Checkpoints.** Training resume, the live inference server, policy evaluation
  (`scripts/evaluate_policy.py`) and run comparison (`scripts/compare_runs.py`) load checkpoints
  with `weights_only=False`, because checkpoints carry curriculum and replay state as Python
  objects. Loading a checkpoint can therefore run arbitrary code. Each checkpoint has a `.sha256`
  sidecar, which detects corruption but is not a signature. Only load checkpoints you produced
  or fully trust. Policy transfer (`--transfer-checkpoint`) reads its source checkpoint with
  `weights_only=True` in a separate process. That limits what the file can do, but still use
  only trusted checkpoints.
- **Config packs.** YAML is parsed with PyYAML's safe loader and validated against strict schemas.
  A config pack can still make training consume a lot of memory or compute, so review packs from
  others before running them.
- **Network server.** The live inference server, which the viewer connects to, has no
  authentication or encryption. It listens on loopback (`127.0.0.1`) unless you pass `--host`
  (`--inference-host` for `scripts/run_demo.py`). One origin list governs both CORS and the
  WebSocket handshake: the frontend dev server's localhost origins plus any you add with
  `--allow-origin` (`--inference-allow-origin`). A browser page from any other origin is refused
  when it opens `/ws` (close code 1008). A client that sends no `Origin` header, such as a script,
  is admitted, so anything that can reach the port can still drive the server. Widen the host only
  on a trusted network or behind a firewall, and do not expose the server to the internet.
- **Variable access policies.** `readable_by`, `writable_by` and `exposed_to` control what an
  agent can read and observe. They are not a confidentiality mechanism: rewards and other
  values derived from hidden state can still reveal it.

## Out of scope

- Resource exhaustion from training itself.
- Reward hacking and other "interesting failures" in learned behaviour. Those are research
  findings, not vulnerabilities; please open an ordinary issue.
- Vulnerabilities in dependencies. Report those upstream.

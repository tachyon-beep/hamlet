# BAC hardware qualification on Linux and WSL2

These are maintained copies of the six hardware tools retained in the November 19 migration. The migration package preserves the original bytes. This version adds a WSL2 admission record and binds capture, runner and verifier to the same capture and protocol versions.

## CPU

On native Linux, capture records the cgroup v2 mount and membership, CPU affinity, and controller delegation from the root to the job. The root supplies the effective CPU set. Each non-root group must supply its CPU quota and memory controls. A child inherits its parent's effective CPU set only when the parent did not delegate the cpuset controller and the child has no cpuset interface. A missing delegated control prevents admission. The runner reads the live hierarchy again before using its budget, and the receipt verifier reconstructs the limits from the captured observations. [Linux cgroup v2 documentation](https://docs.kernel.org/admin-guide/cgroup-v2.html)

On the standard Microsoft WSL2 kernel the cgroup v2 root can lack `cpu.max`, `memory.max` and `memory.current`. Capture checks the process and PID 1 mount views, unified membership, initial cgroup namespace, available controllers, effective cpuset and online CPUs. It intersects those CPU limits with process affinity. Guest `MemAvailable` bounds current memory headroom. Any tighter ancestor quotas and memory limits further reduce the budget. Missing required child controls refuse admission. Root-only memory usage is reported as unsupported.

For a formal run, freeze the candidate, reviewed working-tree inventory, allocation, job and tool references. Supply the approved authorization file and its independently recorded SHA-256 to `control_bac_capture.py`. The controller observes the producer process directly and writes a capture custody manifest only after an admitted result. Give `run_bac_hardware_v1.py` the resulting spec, manifest path, SHA-256 and byte length. Pass the controller’s independently recorded path, SHA-256 and byte length as the `capture_custody_ref` keyword to `verify_bac_hardware_v1.verify(spec_path, job_id, destination, ...)`. The independent verifier checks the completed job and issues its own receipt. Use fresh capture, attempt and receipt destinations for each retry. A CPU workload receipt from the recovered cold launcher covers only its listed cases.

## CUDA

On native Linux, discovery matches each logical Torch device to the NVIDIA inventory by its physical UUID. The locked PyTorch build returns a native UUID object whose canonical text omits the driver's `GPU-` prefix. Capture checks the resulting UUID, model, memory size and requested UUID order. An allocation must cover the physical devices for the entire job.

WSL2 guest NVML has limited visibility into Windows GPU workloads. Guest discovery refuses physical-exclusive CUDA admission. To compare a retained guest GPU inventory with a fresh Windows observation, run the diagnostic with the physical GPU UUID and a new output file. See `python tools/bac_hardware/observe_windows_gpu.py --help` for arguments. A matching Windows process establishes occupancy at observation time. An empty result leaves exclusivity unproved. [NVIDIA WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#features-not-yet-supported)

The unindexed-switch and cross-device contracts each require at least two real devices. The other five CUDA duties each require at least one. The unindexed-switch trial uses `owner_cuda_unindexed_switch.py` in the frozen source inventory. It checks flat and prioritized replay on logical devices 0, 1 and 0 in that order. The controller records the successful pytest call and its raw observations. The independent verifier binds the source digest, process identity and observation times to the admitted job, then checks the physical UUID mapping, CUDA storage location and expected tensor rows for each switch.

To prepare that trial's declaration, run `python tools/bac_hardware/prepare_cuda_switch_contract.py --controller-role ROLE.json --source-root CANDIDATE --environment ENVIRONMENT.json --authority TEXT --output NEW_DIRECTORY`. Supply a serial real-work controller role with its reservation evidence. Use the generated end-phase import entries in the controller identity policy. Include the generated obligation and both required case IDs in the CUDA job, and place the validator inventory in its prerequisites. If the job includes common or strict obligations, combine the validator entries into the job's single sealed inventory. The source, allocation, independent review and receipt procedure above applies to formal execution.

## Check the tooling

From the repository root, run `.venv/bin/python -m pytest -o addopts= -q tools/bac_hardware`. This exercises resource accounting, platform agreement, driver output classification and dependency pins. Actual CPU and CUDA execution evidence has its own source identity and receipts.

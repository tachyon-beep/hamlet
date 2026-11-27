# BAC hardware qualification on WSL2

These are maintained copies of the six hardware tools retained in the November 19 migration. The migration package preserves the original bytes. This version adds a WSL2 admission record and binds capture, runner and verifier to the same capture and protocol versions.

## CPU

On the standard Microsoft WSL2 kernel the cgroup v2 root can lack `cpu.max`, `memory.max` and `memory.current`. Capture checks the process and PID 1 mount views, unified membership, initial cgroup namespace, available controllers, effective cpuset and online CPUs. It intersects those CPU limits with process affinity. Guest `MemAvailable` bounds current memory headroom. Any tighter ancestor quotas and memory limits further reduce the budget. Missing required child controls refuse admission. Root-only memory usage is reported as unsupported.

For a formal run, freeze the candidate, reviewed working-tree inventory, allocation, job and tool references. Supply the approved authorization file and its independently recorded SHA-256 to `control_bac_capture.py`. The controller observes the producer process directly and writes a capture custody manifest only after an admitted result. Give `run_bac_hardware_v1.py` the resulting spec, manifest path, SHA-256 and byte length. Pass the controller’s independently recorded path, SHA-256 and byte length as the `capture_custody_ref` keyword to `verify_bac_hardware_v1.verify(spec_path, job_id, destination, ...)`. The independent verifier checks the completed job and issues its own receipt. Use fresh capture, attempt and receipt destinations for each retry. A CPU workload receipt from the recovered cold launcher covers only its listed cases.

## CUDA

WSL2 guest NVML has limited visibility into Windows GPU workloads. Guest discovery refuses physical-exclusive CUDA admission. To compare a retained guest GPU inventory with a fresh Windows observation, run the diagnostic with the physical GPU UUID and a new output file. See `python tools/bac_hardware/observe_windows_gpu.py --help` for arguments. A matching Windows process establishes occupancy at observation time. An empty result leaves exclusivity unproved. [NVIDIA WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#features-not-yet-supported)

Real CUDA obligations retain their device counts. The unindexed-switch and cross-device contracts each require at least two real devices.

## Check the tooling

From the repository root, run `.venv/bin/python -m pytest -o addopts= -q tools/bac_hardware`. This exercises resource accounting, platform agreement, driver output classification and dependency pins. Actual CPU and CUDA execution evidence has its own source identity and receipts.

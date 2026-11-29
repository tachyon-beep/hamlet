# PW08a standing-01 recording drain failures

**Disposition. Retain the failed standing attempt and admit one fresh full standing attempt on the identical source.** The two real recording publications completed, but missed test deadlines. Current evidence supports a timing-sensitive harness diagnosis. It provides no basis for a recorder change or for accepting the standing gate as passed.

The four-worker, work-stealing CPU run on `e886048c` / `bcf89564` ended with exit 1, 11,592 passes, 38 skips and two failures. Both occurred on gw1; the controller was pinned to CPUs 0–3 and PyTorch/BLAS thread settings were one. The default suite on the same manifest passed both cases. No terminal WIP41 approval was issued.

| gw1 test | Standing duration | Same-source default duration | Standing lockfile-to-generation mtime gap |
|---|---:|---:|---:|
| Naturally timed recording | 12.111 s, failed | 0.974 s, passed | 5.763 s |
| Immediate shutdown drain | 6.563 s, passed | 0.667 s, passed | 2.609 s |
| Concurrent admission fence | 10.275 s, failed | 0.626 s, passed | 5.194 s |

The JUnit durations include phases outside the critical waits. The mtime gaps compare distinct filesystem writes within the fresh per-test directory. They are observations of progress, not stopwatch measurements of individual system calls.

## Observed ordering

1. The naturally timed test admitted two frames and the episode end, released its writer, then timed out after five seconds at line 216. Its observed-write event is set in a `finally` block after the real `_write_episode` returns or raises. The fresh per-directory lock inode had mtime 15:40:15.079945 UTC; the canonical compressed generation had mtime 15:40:20.842952. The alias, sidecar and demo database followed. Thus the writer entered real publication and eventually indexed episode 7.
2. The concurrent test reached line 287. Its preceding assertions establish that the closing thread entered shutdown, the held producer completed without a recorded exception, and real writer stop returned after the admission fence. The test attempted late admission, released the writer in `finally`, and waited five seconds for the closer. The failure reports that the closer was still alive; short-circuit evaluation leaves the writer's precise thread state at that assertion unobserved. The lock inode had mtime 15:40:32.467969, the generation 15:40:37.661494 and the demo database 15:40:39.509979. Later test assertions about the returned ticket, late admission error and immutable shutdown receipt did not execute.
3. Both retained temp directories contain one generation and a byte-identical live alias. Independent LZ4 decompression and MessagePack decoding confirmed frames 0 and 1, reward 1.0 on each, episode 7, reason `cap`, two survival steps and total reward 2.0. Read-only SQLite queries confirmed precisely one episode-recordings row and one indexed lane-0, two-frame sidecar row pointing to the observed generation in each directory. Fixture cleanup performs a synchronous shutdown. It could complete a still-running shutdown after the assertion; these file and row observations do not retroactively satisfy the test deadlines.

The recorder's actual sequence includes directory creation/synchronization, compressed file publication, alias publication and SQLite updates before returning. Shutdown stops the writer, joins it, then checks unresolved work and returns receipts. The test file, recorder implementation and demo database implementation were byte-identical on the preceding T18d candidate, where the same tests passed in both suites.

Between 15:40:15 and 15:40:40 UTC there are retained temp-file mtimes for 38 files from gw0, 15 from gw1 and 13 from gw3 on the same recovery volume. These establish contemporaneous work from other workers. Process-level disk latency, lock acquisition, queue depth and scheduler traces were not captured. The data cannot identify a specific competing process or divide the delay between filesystem work and scheduling.

## Next attempt

Use a new immutable admission/attempt ID and a fresh temp/output directory on the same recovery filesystem. Keep the original command, four-worker topology, source and assertions. Carry forward the failed JUnit, log, dispatch, reconciliation and this diagnostic as a distinct attempt. Collect per-device I/O latency and CPU/I/O pressure over the retry if available. Compare both complete JUnit inventories by node identity. A targeted pass alone cannot clear the standing gate.

If the deadline recurs, give the test harness an explicit suite-level liveness budget around real-durability waits, emit writer/closer stacks, queue state and event timestamps on timeout, and keep the deterministic admission/stop ordering and all persisted-byte, index and receipt assertions. Any changed test source requires its own candidate and verification. Disk-backed durability remains part of the contract.

The machine-readable observations bind the raw JUnits, original log, admission/end/reconciliation, worker witnesses and source files by SHA-256. The `observed/` directory preserves original file bytes for the two failures and adjacent passing control. Original mtimes are in `observations.json`, whose SHA-256 is `e0499afaf489a8e45c541660dfce6b4560b4317c76a98c645b2dff2ca4e1c22e`.

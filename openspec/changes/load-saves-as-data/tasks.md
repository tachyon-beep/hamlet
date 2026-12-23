# Tasks

## 1. Read saves as data

- [ ] 1.1 Save flat prioritised replay's arrays as tensors and move its format version. Verify that sampling after a reload is bitwise the same.
- [ ] 1.2 Route resume, rewind, serving, evaluation and comparison through the restricted reader. Verify with the existing resume suites, and on CUDA before release.
- [ ] 1.3 Remove `allow_unsafe_pickle`. Verify with a harmless test object that sets a flag if it ever runs, opened through each command.
- [ ] 1.4 Record both decisions in DECISIONS and leave the dangerous mode proposal in place, with a note that it now has to add unsafe loading back. Verify that the proposal still reads as not decided.
- [ ] 1.5 Rewrite the checkpoint paragraph in SECURITY.md and add one sentence with a link in RUNTIME §8.4, EXPORT, `run.md`, `evaluation.md` and `candidate.md`. Verify that each link resolves.

## 2. Accept every donor

- [ ] 2.1 Add a donor test for each of the four replay types. Verify that the donor file is unchanged after transfer.

## 3. Name the recovery point

- [ ] 3.1 Attach the run note to every training error. Verify with an exhausted work limit, a failed sample and an ordinary `ValueError`.
- [ ] 3.2 Give the recorder a named error for a full queue and a failed write, and document `max_queue_size`. Verify by filling a queue of one with the writer held, and with a write that fails while the run is closing.

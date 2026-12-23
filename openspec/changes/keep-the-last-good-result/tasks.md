# Tasks

## 1. Compiler

- [ ] 1.1 Separate publishing from clean-up. Verify by removing the old file between listing and deletion.
- [ ] 1.2 Let `inspect PACK` choose the artifact that matches the pack when an old one is left over. Today it refuses two. Verify with a protected old file.

## 2. Viewer

- [ ] 2.1 Catch a refused or unreadable save where it is loaded, report it, remember its digest and carry on playing. Verify with automatic loading on, using a save that fails identity, a damaged one and a valid one after them.
- [ ] 2.2 Check a save before a manual refresh closes the open episode. Verify that the episode continues after a refusal.
- [ ] 2.3 Use `meterColor` in `AspatialView.vue`. Verify in its component test at 0.2 and 0.55.
- [ ] 2.4 Correct the two sentences in VISUALISATION §1 about failed loads. Verify against the new message.

## 3. Reports

- [ ] 3.1 Rename the entropy tag and its manual row to say normalised score entropy. Verify that no page still calls it policy entropy.
- [ ] 3.2 Add the item sequence to `inspect`. Verify on a pack with one replacement rule.

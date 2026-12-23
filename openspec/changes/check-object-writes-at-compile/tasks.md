# Tasks

## 1. Check loops

- [ ] 1.1 Pass the collection's groups into `check_path` and test the write against each. Verify that the sealed watchlist fixture is refused at compile.
- [ ] 1.2 Rebuild the rollback tests that rely on that fixture failing during play, so that they reach the kept runtime check without the compiler. Verify that they still prove rollback.

## 2. Check effects

- [ ] 2.1 Work out which item groups each item effect can target and test its hooks against them. Verify with one permitted and one sealed group.
- [ ] 2.2 Repeat the check when loading an artifact. Verify with an edited artifact, as the slot-claims tests do.
- [ ] 2.3 Update the write table in VFS §4.3. Verify that no row still names a runtime-only case.

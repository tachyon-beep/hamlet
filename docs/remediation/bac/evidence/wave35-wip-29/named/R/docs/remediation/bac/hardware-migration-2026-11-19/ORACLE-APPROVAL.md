# Oracle scope approval received after the pause

On 2026-11-15, the user answered **“Approve the narrower oracle scenario”** to the reviewed capability-change question.

Approved current-run semantics:

- Sample only legal actions.
- Reject scripted actions that are illegal in their actual predecessor state; do not rewrite them.
- Fail the requested run if all worlds finish before its requested horizon. Completion on the final requested vector remains valid.
- Preserve cross-version comparison through explicitly selected per-side drivers, as described in Astra's reviewed decision. Do not silently substitute scenarios or label a failed comparison as agreement.

The original reviewed proposal is recovered at `.superpowers/sdd/2026-11-01-bac-remediation-upgrades/bac-oracle-contract-astra.md`; its exact published bytes also remain in WIP28.

This resolves the scope decision that the November 14 handoff called pending. No implementation or tests followed the approval. **The pause remains effective until John explicitly directs resumption.** The November 19 request authorizes making the useful project state durable for hardware migration, not restarting BAC development.

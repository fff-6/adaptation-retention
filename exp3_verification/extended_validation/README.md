# Extended validation of the original matched-query replay

Forensic audit of the ten-stream Table 4 replay: input provenance
(SHA-256 per input), replayed stream results, candidate decisions, and
paired score checks. Confirms the historical write accounting while showing
that the historical tail recall of 0.50 reflects post-event scoring windows;
under the strict event-internal definition both arms have tail recall 0
(see `ORIGINAL_REPLAY_AUDIT.md`).

- `code/audit_original.py` — audit entry point
- `ORIGINAL_AUDIT_DATA/` — audit tables (two large CSVs gzipped)

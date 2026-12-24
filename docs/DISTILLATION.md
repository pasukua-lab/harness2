# Post-run dataset distillation

Harness II distillation is a standalone, deterministic post-run pipeline. It does not
import or depend on Harness Studio.

## Command

```bash
harness distill --runs runs/ --out distilled/ --format sft --policy distill-policy.json
```

Formats: `sft` (prompt/answer rows), `tools` (tool trajectories), and `dpo`
(chosen/rejected candidates matched by task ID). Use `--dry-run` to inspect counts
without writing output.

A run is eligible only when it has an explicit zero exit code, passing tests and lint,
diff evidence, verification references, task identity, and lineage satisfying policy.
Missing or failed evidence is quarantined. A configured license/model allowlist is
an allowlist, not a score. Secrets and PII cause quarantine; the quarantine record
contains redacted text only. Evaluation paths and denied/out-of-scope paths are excluded.

The input contract accepts `run.json` or `result.json` in each run directory, plus
existing Harness II `summary.json` selections that point at `chosen_run_dir`.
Verification can be inline under `verification` or in `verification.json`.
Required fields include `task_id`, `exit_code`, `tests`, `lint`, `diff`,
`lineage.license`, `lineage.model_family`, and lineage/verification references.
The exact accepted status values are documented in the code and enforced strictly.

Outputs:
- `dataset.jsonl`: accepted training rows with SHA-256 hashes and references.
- `quarantine.jsonl`: rejected records and explicit reasons.
- `manifest.json`: deterministic counts and file-content digests.
- `artifacts/skills`, `artifacts/guardrails`, `artifacts/experience`: extracted
  non-training artifacts, kept separate from dataset rows.

Raw session dumps are never ingested. Repeated retry/tool-loop steps are stripped
unless the run explicitly sets `recovery_steps_enabled: true`. No model/API calls
are made by this command.

# Copyright 2026
# Licensed under the Apache License, Version 2.0

"""Deterministic, policy-gated distillation of completed Harness² runs."""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|secret|password)\\s*[:=]\\s*['\"]?[^\\s,'\";]+"),
    re.compile(r"(?i)\\bBearer\\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\\s\\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
)
PII_PATTERNS = (
    re.compile(r"(?i)\\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}\\b"),
    re.compile(r"(?<!\\d)(?:\\+?\\d[ .()-]?){8,14}\\d(?!\\d)"),
)
RAW_DUMP_NAMES = {"session.jsonl", "transcript.jsonl", "events.jsonl", "raw_session.json", "session.dump"}
THRASHING_MARKERS = ("retrying same failed command", "repeatedly retry", "tool call loop")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_files(root: Path):
    for name in ("run.json", "result.json", "verification.json", "summary.json"):
        yield from sorted(root.rglob(name))


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def redact(value: Any) -> tuple[Any, list[str]]:
    reasons: list[str] = []
    if isinstance(value, str):
        result = value
        for pattern in SECRET_PATTERNS:
            if pattern.search(result):
                reasons.append("secret_detected")
                result = pattern.sub("[REDACTED_SECRET]", result)
        for pattern in PII_PATTERNS:
            if pattern.search(result):
                reasons.append("pii_detected")
                result = pattern.sub("[REDACTED_PII]", result)
        # Absolute paths and home-directory paths are not useful training content.
        result = re.sub(r"(?<![A-Za-z0-9])/(?:home|Users|tmp|private|workspace)/[^\\s\"']+", "[REDACTED_PATH]", result)
        return result, sorted(set(reasons))
    if isinstance(value, list):
        out = []
        for item in value:
            clean, found = redact(item)
            out.append(clean)
            reasons.extend(found)
        return out, sorted(set(reasons))
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            clean_key, key_reasons = redact(str(key))
            clean, found = redact(item)
            out[clean_key] = clean
            reasons.extend(key_reasons + found)
        return out, sorted(set(reasons))
    return value, []


def _status_pass(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.lower() in {"pass", "passed", "success", "successful", "ok"}
    if isinstance(value, dict):
        status = value.get("status")
        return value.get("passed") is True or (
            isinstance(status, str) and status.lower() in {
                "pass", "passed", "success", "successful", "ok"
            }
        )
    return False


def _verification(run: dict, run_dir: Path) -> tuple[bool, list[str], dict]:
    evidence = run.get("verification") or {}
    evidence_path = run_dir / "verification.json"
    if evidence_path.is_file():
        try:
            external = _read(evidence_path)
            evidence = {**external, **evidence}
        except (OSError, ValueError):
            return False, ["verification_artifact_unreadable"], {}
    reasons = []
    exit_code = run.get("exit_code", evidence.get("exit_code"))
    if exit_code != 0:
        reasons.append("missing_or_nonzero_exit_code")
    for key in ("tests", "lint"):
        if not _status_pass(run.get(key, evidence.get(key))):
            reasons.append(f"{key}_not_verified_pass")
    diff = run.get("diff", evidence.get("diff"))
    if not isinstance(diff, (dict, list)) or not diff:
        reasons.append("missing_diff_evidence")
    elif isinstance(diff, dict) and diff.get("clean") is False:
        reasons.append("diff_check_failed")
    refs = run.get("verification_refs", evidence.get("refs", []))
    if not refs and not evidence_path.is_file():
        reasons.append("missing_verification_refs")
    return not reasons, reasons, evidence


def _policy_reasons(run: dict, policy: dict) -> list[str]:
    reasons = []
    lineage = run.get("lineage") or {}
    license_name = str(lineage.get("license") or run.get("license") or "").strip()
    model_family = str(lineage.get("model_family") or run.get("model_family") or "").strip()
    allowed_licenses = policy.get("allowed_licenses", [])
    allowed_models = policy.get("allowed_model_families", [])
    if not license_name:
        reasons.append("lineage_license_missing")
    elif allowed_licenses and license_name not in allowed_licenses:
        reasons.append(f"license_not_allowed:{license_name}")
    if not model_family:
        reasons.append("model_lineage_missing")
    elif allowed_models and model_family not in allowed_models:
        reasons.append(f"model_lineage_not_allowed:{model_family}")
    if policy.get("require_lineage_refs", True) and not (
        lineage.get("source_ref") or lineage.get("model_ref") or run.get("lineage_ref")
    ):
        reasons.append("lineage_reference_missing")
    return reasons


def _changed_paths(run: dict) -> list[str]:
    changed = run.get("changed_paths")
    if changed is None:
        diff = run.get("diff")
        changed = diff.get("paths", []) if isinstance(diff, dict) else diff
    if isinstance(changed, str):
        return [changed]
    return list(changed or [])


def _scope_reasons(run: dict, policy: dict) -> list[str]:
    changed = _changed_paths(run)
    allowed = policy.get("allowed_paths", ["**"])
    denied = policy.get("denied_paths", [])
    reasons = []
    for path in changed:
        normalized = str(path).replace("\\", "/").lstrip("./")
        if any(fnmatch.fnmatch(normalized, pattern) for pattern in denied):
            reasons.append(f"out_of_scope_edit:{normalized}")
        elif allowed and not any(fnmatch.fnmatch(normalized, pattern) for pattern in allowed):
            reasons.append(f"out_of_scope_edit:{normalized}")
    return reasons


def _payload(run: dict, run_dir: Path) -> dict:
    payload = dict(run)
    for key in ("session_dump", "raw_session", "transcript", "events"):
        payload.pop(key, None)
    # Do not include arbitrary files or raw session streams in training rows.
    for name in RAW_DUMP_NAMES:
        (run_dir / name)  # explicitly recognized; never read
    steps = payload.get("steps")
    if isinstance(steps, list):
        recovery = bool(payload.get("recovery_steps_enabled"))
        cleaned = []
        for step in steps:
            rendered = json.dumps(step, sort_keys=True).lower()
            if not recovery and any(marker in rendered for marker in THRASHING_MARKERS):
                continue
            cleaned.append(step)
        payload["steps"] = cleaned
    return payload


def _candidate_records(runs_dir: Path):
    seen: set[tuple[str, str]] = set()
    for path in _json_files(runs_dir):
        try:
            data = _read(path)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        records = []
        if path.name == "summary.json":
            for mode, selection in (data.get("selections") or {}).items():
                if isinstance(selection, dict) and selection.get("chosen_run_dir"):
                    run_dir = Path(selection["chosen_run_dir"])
                    if not run_dir.is_absolute():
                        run_dir = (path.parent / run_dir).resolve()
                    run_record = {}
                    for candidate in (run_dir / "run.json", run_dir / "result.json"):
                        if candidate.is_file():
                            try:
                                run_record = _read(candidate)
                                break
                            except (OSError, ValueError):
                                pass
                    lineage_file = run_dir / "lineage.json"
                    if lineage_file.is_file():
                        try:
                            run_record["lineage"] = _read(lineage_file)
                        except (OSError, ValueError):
                            run_record["lineage"] = {}
                    if not (run_record.get("answer") or run_record.get("output")):
                        # Native Harness II rollout directories keep the selected
                        # deliverable and full trajectory as plain-text artifacts.
                        answer_file = run_dir / "answer.txt"
                        trajectory_file = run_dir / "trajectory.md"
                        task_candidates = (
                            run_dir / "task.md",
                            run_dir.parent / "task.md",
                            path.parent / "task.md",
                            path.parent / "context" / "task.md",
                        )
                        if answer_file.is_file():
                            run_record["answer"] = answer_file.read_text(encoding="utf-8")
                        if trajectory_file.is_file():
                            run_record["steps"] = [{
                                "type": "trajectory",
                                "content": trajectory_file.read_text(encoding="utf-8"),
                            }]
                        for task_file in task_candidates:
                            if task_file.is_file():
                                run_record["prompt"] = task_file.read_text(encoding="utf-8")
                                break
                    records.append((run_dir, {
                        **run_record, **selection, "task_id": data.get("task_id"),
                        "mode": mode, "summary_ref": str(path),
                    }))
        elif path.name in {"run.json", "result.json"}:
            records.append((path.parent, data))
        for run_dir, record in records:
            key = (str(run_dir.resolve()), str(record.get("run_id") or record.get("task_id") or ""))
            if key not in seen:
                seen.add(key)
                yield run_dir, record


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _near_duplicate(text: str, prior: list[str], threshold: float) -> bool:
    normalized = " ".join(text.lower().split())
    if not normalized:
        return False
    for old in prior:
        if normalized == old or difflib.SequenceMatcher(None, normalized, old).ratio() >= threshold:
            return True
    return False


def _training_row(record: dict, fmt: str, task_id: str, status: str) -> dict | None:
    prompt = record.get("prompt") or record.get("task_prompt") or record.get("task")
    answer = record.get("answer") or record.get("output") or record.get("final_answer")
    steps = record.get("steps") or record.get("tool_calls") or []
    if fmt == "sft" and (prompt is None or answer is None):
        return None
    if fmt == "tools" and not steps:
        return None
    row = {
        "task_id": task_id,
        "format": fmt,
        "review_status": status,
        "prompt": prompt,
        "answer": answer,
        "trajectory": steps if fmt == "tools" else None,
        "lineage_ref": record.get("lineage_ref") or record.get("lineage", {}),
        "verification_refs": record.get("verification_refs") or record.get("verification", {}).get("refs", []),
    }
    return {k: v for k, v in row.items() if v is not None}


def distill(runs: Path, out: Path, fmt: str, policy_path: Path, dry_run: bool = False) -> dict:
    if fmt not in {"sft", "tools", "dpo"}:
        raise ValueError("format must be sft, tools, or dpo")
    policy = _read(policy_path)
    eval_paths = [str(p).replace("\\", "/") for p in policy.get("eval_paths", [])]
    accepted, quarantined, artifact_notes = [], [], []
    seen_hashes: set[str] = set()
    seen_text: list[str] = []
    candidates = list(_candidate_records(runs))
    for run_dir, original in candidates:
        run = dict(original)
        reasons = []
        verified, verify_reasons, evidence = _verification(run, run_dir)
        run = {**evidence, **run}
        reasons.extend(verify_reasons)
        reasons.extend(_policy_reasons(run, policy))
        reasons.extend(_scope_reasons(run, policy))
        changed = _changed_paths(run)
        if any(any(fnmatch.fnmatch(str(p), pattern) for pattern in eval_paths) for p in changed):
            reasons.append("eval_data_overlap")
        clean, hygiene_reasons = redact(_payload(run, run_dir))
        if hygiene_reasons:
            reasons.extend(hygiene_reasons)
        task_id = str(run.get("task_id") or "")
        if not task_id:
            reasons.append("task_id_missing")
        if reasons:
            quarantined.append({
                "task_id": task_id, "run_ref": str(run_dir),
                "review_status": "quarantined", "reasons": sorted(set(reasons)),
                "redacted_record": clean,
            })
            continue
        row = _training_row(clean, fmt, task_id, "verified")
        if row is None:
            quarantined.append({
                "task_id": task_id, "run_ref": str(run_dir),
                "review_status": "quarantined",
                "reasons": ["required_training_fields_missing"],
            })
            continue
        row["run_ref"] = str(run_dir)
        row["verification_ref"] = str(run_dir / "verification.json") if (run_dir / "verification.json").exists() else clean.get("verification_refs", [])
        row["lineage_ref"] = clean.get("lineage_ref") or clean.get("lineage", {})
        digest = _canonical_hash(row)
        row["content_sha256"] = digest
        canonical_text = json.dumps(row, sort_keys=True, ensure_ascii=False)
        threshold = float(policy.get("near_duplicate_threshold", 0.96))
        if digest in seen_hashes or _near_duplicate(canonical_text, seen_text, threshold):
            quarantined.append({
                "task_id": task_id, "run_ref": str(run_dir),
                "review_status": "quarantined", "reasons": ["duplicate_or_near_duplicate"],
            })
            continue
        seen_hashes.add(digest)
        seen_text.append(" ".join(canonical_text.lower().split()))
        accepted.append(row)
        for folder, keys in (("skills", ("skills",)), ("guardrails", ("guardrails",)), ("experience", ("experience_notes", "lessons"))):
            for key in keys:
                value = clean.get(key)
                if value:
                    artifact_notes.append((folder, task_id, value))
    if fmt == "dpo":
        by_task: dict[str, list[tuple[Path, dict]]] = {}
        for run_dir, record in candidates:
            task = str(record.get("task_id") or "")
            if task:
                by_task.setdefault(task, []).append((run_dir, record))
        pairs = []
        for task_id, records in sorted(by_task.items()):
            good = next(((d, r) for d, r in records
                         if _verification(r, d)[0] and not _policy_reasons(r, policy)
                         and not _scope_reasons(r, policy)), None)
            bad = next(((d, r) for d, r in records
                        if not _verification(r, d)[0] and not _policy_reasons(r, policy)
                        and not _scope_reasons(r, policy)), None)
            if good and bad:
                good_dir, good_record = good
                bad_dir, bad_record = bad
                clean_good, chosen_reasons = redact(_payload(good_record, good_dir))
                clean_bad, rejected_reasons = redact(_payload(bad_record, bad_dir))
                chosen = clean_good.get("answer") or clean_good.get("output") or ""
                rejected = clean_bad.get("answer") or clean_bad.get("output") or ""
                if chosen_reasons or rejected_reasons or not chosen or not rejected:
                    continue
                pair = {"task_id": task_id, "chosen": chosen, "rejected": rejected,
                        "review_status": "unreviewed",
                        "lineage_ref": good_record.get("lineage_ref") or good_record.get("lineage", {}),
                        "verification_refs": good_record.get("verification_refs", []),
                        "run_ref": str(good_dir)}
                pair["content_sha256"] = _canonical_hash(pair)
                pairs.append(pair)
        accepted = pairs
    manifest = {
        "schema_version": "1.0",
        "format": fmt,
        "source_runs": str(runs),
        "policy_ref": str(policy_path),
        "counts": {
            "discovered": len(candidates), "accepted": len(accepted),
            "quarantined": len(quarantined),
            "unreviewed": sum(r.get("review_status") == "unreviewed" for r in accepted),
            "verified": sum(r.get("review_status") == "verified" for r in accepted),
        },
        "dataset_sha256": _canonical_hash(accepted),
        "quarantine_sha256": _canonical_hash(quarantined),
    }
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / "dataset.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in accepted), encoding="utf-8")
        (out / "quarantine.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in quarantined), encoding="utf-8")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for folder in ("skills", "guardrails", "experience"):
            (out / "artifacts" / folder).mkdir(parents=True, exist_ok=True)
        for folder, task_id, value in artifact_notes:
            target = out / "artifacts" / folder / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', task_id)}.json"
            target.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest

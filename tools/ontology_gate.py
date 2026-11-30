#!/usr/bin/env python3
"""ontology_gate.py — millisecond pre-execution entity-state gate for Anamnesis.

Queries materialized `ontology_nodes` and `ontology_claims` directly with
zero embedding/LLM overhead so shell hooks and MCP callers can verify entity
lifecycle state before running side effects against retired or deprecated
targets. Fails open cleanly when the database or ontology tables are absent.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_BLOCKED_STATUSES: tuple[str, ...] = (
    "retired",
    "deprecated",
    "decommissioned",
    "blocked",
)
DEFAULT_COMMAND_NODE_KINDS: tuple[str, ...] = (
    "host",
    "service",
    "machine",
    "environment",
)
RULE_ID = "ONTOLOGY-ENTITY-STATUS"
_MIN_ALIAS_LEN = 3


def format_repair_feedback(rule_id: str, observed: str, repair_hint: str) -> str:
    """Format deterministic repair feedback for hook stderr and telemetry."""
    return f"[RULE {rule_id}] Blocked: {observed}. Fix: {repair_hint}"


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _parse_json_list(raw: Any) -> list[str]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []
        return [str(item).strip() for item in parsed if str(item).strip()]
    except ValueError:
        return []


def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _resolve_replacement(
    conn: sqlite3.Connection,
    node_id: str,
    attrs: dict[str, Any],
) -> str:
    for key in ("replaced_by", "superseded_by", "replacement"):
        val = attrs.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    if not _has_table(conn, "ontology_claims"):
        return ""
    try:
        row = conn.execute(
            """
            SELECT object_id_or_literal
            FROM ontology_claims
            WHERE subject_id = ?
              AND predicate IN ('replaced_by', 'superseded_by')
              AND governance_status = 'active'
            ORDER BY confidence DESC, claim_id ASC
            LIMIT 1
            """,
            (node_id,),
        ).fetchone()
    except sqlite3.Error:
        return ""
    if row and row[0]:
        return str(row[0]).strip()
    return ""


def _build_node_result(
    conn: sqlite3.Connection,
    row: Sequence[Any],
    blocked_statuses: Sequence[str],
    *,
    matched_token: str = "",
) -> dict[str, Any]:
    node_id, node_kind, canonical_name, status, attrs_raw, aliases_raw = row[:6]
    norm_status = str(status or "active").strip().lower()
    blocked_set = {s.strip().lower() for s in blocked_statuses if s.strip()}
    attrs = _parse_json_dict(attrs_raw)
    aliases = _parse_json_list(aliases_raw)
    replacement = _resolve_replacement(conn, str(node_id), attrs)
    reason = str(attrs.get("reason") or "").strip()

    if norm_status in blocked_set:
        observed = f"'{canonical_name}' ({node_kind}, id={node_id}) has status '{norm_status}'"
        if reason:
            observed = f"{observed} ({reason})"
        if replacement:
            repair_hint = f"Use active replacement '{replacement}' instead of '{canonical_name}'."
        else:
            repair_hint = (
                f"Update the operation to target an active replacement instead of '{canonical_name}'."
            )
        return {
            "allowed": False,
            "matched": True,
            "rule_id": RULE_ID,
            "node_id": node_id,
            "node_kind": node_kind,
            "canonical_name": canonical_name,
            "matched_token": matched_token or canonical_name,
            "status": norm_status,
            "replacement": replacement or None,
            "reason": reason or None,
            "observed": observed,
            "expected": "target entity status='active'",
            "repair_hint": repair_hint,
            "feedback": format_repair_feedback(RULE_ID, observed, repair_hint),
            "aliases": aliases,
        }

    return {
        "allowed": True,
        "matched": True,
        "rule_id": None,
        "node_id": node_id,
        "node_kind": node_kind,
        "canonical_name": canonical_name,
        "matched_token": matched_token or canonical_name,
        "status": norm_status,
        "replacement": replacement or None,
        "aliases": aliases,
    }


def _fail_open_result(**extra: Any) -> dict[str, Any]:
    res: dict[str, Any] = {
        "allowed": True,
        "matched": False,
        "rule_id": None,
        "status": None,
        "replacement": None,
    }
    res.update(extra)
    return res


def check_entity_state(
    conn: sqlite3.Connection,
    target: str,
    *,
    node_kind: str | None = None,
    blocked_statuses: Sequence[str] = DEFAULT_BLOCKED_STATUSES,
) -> dict[str, Any]:
    """Check one entity ID, canonical name, or alias against `ontology_nodes`."""
    needle = (target or "").strip()
    if not needle:
        return _fail_open_result(target="")
    if not _has_table(conn, "ontology_nodes"):
        return _fail_open_result(target=needle, note="ontology_nodes table missing")

    needle_lower = needle.lower()
    sql = (
        "SELECT node_id, node_kind, canonical_name, status, attributes_json, aliases_json "
        "FROM ontology_nodes"
    )
    params: list[Any] = []
    if node_kind:
        sql += " WHERE lower(node_kind) = ?"
        params.append(node_kind.strip().lower())

    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        return _fail_open_result(target=needle, note=f"sqlite error: {exc}")

    # Fast exact match on node_id or canonical_name first, then alias fallback.
    for row in rows:
        nid = str(row[0] or "").strip().lower()
        cname = str(row[2] or "").strip().lower()
        if needle_lower in (nid, cname):
            return _build_node_result(conn, row, blocked_statuses, matched_token=needle)

    for row in rows:
        aliases = _parse_json_list(row[5])
        for alias in aliases:
            if alias.lower() == needle_lower:
                return _build_node_result(conn, row, blocked_statuses, matched_token=alias)

    return _fail_open_result(target=needle)


def _compile_token_pattern(token: str) -> re.Pattern[str]:
    escaped = re.escape(token)
    return re.compile(rf"(?:^|[^A-Za-z0-9_.-]){escaped}(?:$|[^A-Za-z0-9_.-])", re.IGNORECASE)


def check_command_targets(
    conn: sqlite3.Connection,
    text: str,
    *,
    node_kinds: Sequence[str] = DEFAULT_COMMAND_NODE_KINDS,
    blocked_statuses: Sequence[str] = DEFAULT_BLOCKED_STATUSES,
) -> dict[str, Any]:
    """Scan a shell command or prompt snippet for blocked ontology entity references."""
    raw = (text or "").strip()
    if not raw:
        return _fail_open_result()
    if not _has_table(conn, "ontology_nodes"):
        return _fail_open_result(note="ontology_nodes table missing")

    blocked_lower = [s.strip().lower() for s in blocked_statuses if s.strip()]
    if not blocked_lower:
        return _fail_open_result()

    placeholders = ",".join("?" for _ in blocked_lower)
    sql = (
        "SELECT node_id, node_kind, canonical_name, status, attributes_json, aliases_json "
        f"FROM ontology_nodes WHERE lower(status) IN ({placeholders})"
    )
    params: list[Any] = list(blocked_lower)

    cleaned_kinds = [k.strip().lower() for k in node_kinds if k and k.strip()]
    if cleaned_kinds:
        kind_ph = ",".join("?" for _ in cleaned_kinds)
        sql += f" AND lower(node_kind) IN ({kind_ph})"
        params.extend(cleaned_kinds)

    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        return _fail_open_result(note=f"sqlite error: {exc}")

    for row in rows:
        candidates: list[str] = []
        for primary in (str(row[0] or "").strip(), str(row[2] or "").strip()):
            if primary and len(primary) >= _MIN_ALIAS_LEN:
                candidates.append(primary)
        for alias in _parse_json_list(row[5]):
            if len(alias) >= _MIN_ALIAS_LEN:
                candidates.append(alias)
        for token in candidates:
            if _compile_token_pattern(token).search(raw):
                return _build_node_result(conn, row, blocked_statuses, matched_token=token)

    return _fail_open_result()


def check_db_file(
    db_path: Path | str,
    *,
    target: str | None = None,
    text: str | None = None,
    node_kind: str | None = None,
    node_kinds: Sequence[str] | None = None,
    blocked_statuses: Sequence[str] = DEFAULT_BLOCKED_STATUSES,
) -> dict[str, Any]:
    """Open an SQLite DB read-only and run target/command check, failing open on errors."""
    path = Path(db_path).expanduser()
    if not path.is_file():
        return _fail_open_result(note="database file absent")

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=0.5)
        if target:
            return check_entity_state(
                conn,
                target,
                node_kind=node_kind,
                blocked_statuses=blocked_statuses,
            )
        if text is not None:
            kinds = node_kinds if node_kinds is not None else DEFAULT_COMMAND_NODE_KINDS
            return check_command_targets(
                conn,
                text,
                node_kinds=kinds,
                blocked_statuses=blocked_statuses,
            )
        return _fail_open_result()
    except (OSError, sqlite3.Error) as exc:
        return _fail_open_result(note=f"fail-open: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _default_db_path() -> Path:
    if os.environ.get("ANAMNESIS_DB"):
        return Path(os.environ["ANAMNESIS_DB"]).expanduser()
    home = Path(os.environ.get("ANAMNESIS_HOME") or (Path.home() / ".anamnesis")).expanduser()
    return home / "memory.db"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-execution entity-state gate for Anamnesis")
    parser.add_argument("--db", default=None, help="Path to Anamnesis SQLite database")
    parser.add_argument("--target", default=None, help="Entity ID, canonical name, or alias to check")
    parser.add_argument("--text", default=None, help="Command or prompt text to scan for retired entities")
    parser.add_argument("--kind", default=None, help="Optional node_kind filter")
    parser.add_argument("--json", action="store_true", help="Print JSON verdict to stdout")
    args = parser.parse_args(argv)

    if not args.target and args.text is None:
        parser.error("provide --target or --text")

    db_path = Path(args.db) if args.db else _default_db_path()
    kinds: Iterable[str] | None = (args.kind,) if args.kind else None
    result = check_db_file(
        db_path,
        target=args.target,
        text=args.text,
        node_kind=args.kind,
        node_kinds=tuple(kinds) if kinds is not None else None,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    if not result.get("allowed", True):
        if not args.json:
            print(result.get("feedback") or result.get("repair_hint") or "Blocked", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

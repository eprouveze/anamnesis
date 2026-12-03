#!/usr/bin/env python3
"""Tests for ontology_gate.py — millisecond pre-execution entity-state gating.

    python3 -m unittest discover -s tools -p 'test_*.py' -v
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anamnesis_ontology as ontology  # noqa: E402
import ontology_gate  # noqa: E402


def _make_db(tmp: Path) -> Path:
    db_path = tmp / "memory.db"
    conn = sqlite3.connect(str(db_path))
    ontology.ensure_ontology_schema(conn)
    now = "2026-11-30T00:00:00Z"
    conn.execute(
        """
        INSERT INTO ontology_nodes
            (node_id, node_kind, canonical_name, status, source_registry, source_path,
             attributes_json, aliases_json, compiled_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "host/worker-02",
            "host",
            "worker-02",
            "active",
            "hosts",
            "data/hosts.json",
            json.dumps({"role": "compute", "region": "eu-west-1"}),
            json.dumps(["prod-worker", "10.0.0.42"]),
            now,
        ),
    )
    conn.execute(
        """
        INSERT INTO ontology_nodes
            (node_id, node_kind, canonical_name, status, source_registry, source_path,
             attributes_json, aliases_json, compiled_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "host/legacy-worker-01",
            "host",
            "legacy-worker-01",
            "retired",
            "hosts",
            "data/hosts.json",
            json.dumps({"replaced_by": "worker-02", "reason": "decommissioned 2026-09"}),
            json.dumps(["old-worker", "10.0.0.41"]),
            now,
        ),
    )
    conn.execute(
        """
        INSERT INTO ontology_nodes
            (node_id, node_kind, canonical_name, status, source_registry, source_path,
             attributes_json, aliases_json, compiled_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "service/legacy-billing",
            "service",
            "legacy-billing",
            "deprecated",
            "services",
            "data/services.json",
            json.dumps({}),
            json.dumps(["billing-v1", "b1"]),
            now,
        ),
    )
    conn.execute(
        """
        INSERT INTO ontology_claims
            (claim_id, subject_id, predicate, object_id_or_literal, source_kind, source_path,
             evidence_span, provenance_origin, asserted_at, confidence, epistemic_status,
             governance_status, verification_status, compiled_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "claim:replaced-legacy-billing",
            "service/legacy-billing",
            "replaced_by",
            "service/billing-v2",
            "registry",
            "data/services.json",
            None,
            "git",
            now,
            1.0,
            "asserted",
            "active",
            "verified",
            now,
        ),
    )
    conn.commit()
    conn.close()
    return db_path


class TestOntologyGate(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = _make_db(self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_active_entity_allowed(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            for target in ("host/worker-02", "worker-02", "prod-worker"):
                res = ontology_gate.check_entity_state(conn, target)
                self.assertTrue(res["allowed"], msg=res)
                self.assertTrue(res["matched"], msg=res)
                self.assertEqual(res["status"], "active")
                self.assertEqual(res["node_id"], "host/worker-02")
        finally:
            conn.close()

    def test_retired_entity_blocked_by_id_name_and_alias(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            for target in ("host/legacy-worker-01", "legacy-worker-01", "old-worker", "10.0.0.41"):
                res = ontology_gate.check_entity_state(conn, target)
                self.assertFalse(res["allowed"], msg=res)
                self.assertTrue(res["matched"])
                self.assertEqual(res["rule_id"], "ONTOLOGY-ENTITY-STATUS")
                self.assertEqual(res["status"], "retired")
                self.assertEqual(res["replacement"], "worker-02")
                self.assertIn("worker-02", res["repair_hint"])
                self.assertIn("[RULE ONTOLOGY-ENTITY-STATUS]", res["feedback"])
                self.assertIn("Fix:", res["feedback"])
        finally:
            conn.close()

    def test_replacement_resolved_from_ontology_claims(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            res = ontology_gate.check_entity_state(conn, "billing-v1")
            self.assertFalse(res["allowed"])
            self.assertEqual(res["status"], "deprecated")
            self.assertEqual(res["replacement"], "service/billing-v2")
            self.assertIn("service/billing-v2", res["repair_hint"])
        finally:
            conn.close()

    def test_check_command_targets_blocks_retired_and_avoids_substrings(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            blocked_ssh = ontology_gate.check_command_targets(conn, "ssh legacy-worker-01 uptime")
            self.assertFalse(blocked_ssh["allowed"])
            self.assertEqual(blocked_ssh["node_id"], "host/legacy-worker-01")

            blocked_alias = ontology_gate.check_command_targets(conn, "rsync -av data/ old-worker:/tmp")
            self.assertFalse(blocked_alias["allowed"])
            self.assertEqual(blocked_alias["node_id"], "host/legacy-worker-01")

            ok_active = ontology_gate.check_command_targets(conn, "ssh worker-02 uptime")
            self.assertTrue(ok_active["allowed"])

            # Boundary + min length (<3 chars 'b1' alias ignored, substring does not match)
            ok_substr = ontology_gate.check_command_targets(conn, "echo my-legacy-worker-010 && echo b1")
            self.assertTrue(ok_substr["allowed"], msg=ok_substr)
        finally:
            conn.close()

    def test_fail_open_on_missing_or_corrupt_db_or_missing_tables(self) -> None:
        missing = ontology_gate.check_db_file(self.tmp / "does-not-exist.db", target="legacy-worker-01")
        self.assertTrue(missing["allowed"])
        self.assertFalse(missing["matched"])

        corrupt_path = self.tmp / "corrupt.db"
        corrupt_path.write_bytes(b"not a sqlite db at all")
        corrupt = ontology_gate.check_db_file(corrupt_path, target="legacy-worker-01")
        self.assertTrue(corrupt["allowed"])
        self.assertFalse(corrupt["matched"])

        empty_db = self.tmp / "empty.db"
        sqlite3.connect(str(empty_db)).close()
        no_tables = ontology_gate.check_db_file(empty_db, target="legacy-worker-01")
        self.assertTrue(no_tables["allowed"])
        self.assertFalse(no_tables["matched"])

    def test_latency_under_one_second_for_200_lookups(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            t0 = time.monotonic()
            for i in range(200):
                target = "legacy-worker-01" if i % 2 == 0 else "worker-02"
                ontology_gate.check_entity_state(conn, target)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.0, f"200 lookups took {elapsed:.3f}s")
        finally:
            conn.close()

    def test_cli_exit_codes_and_repair_feedback(self) -> None:
        script = str(Path(__file__).resolve().parent / "ontology_gate.py")

        blocked = subprocess.run(
            [sys.executable, script, "--db", str(self.db_path), "--target", "legacy-worker-01"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(blocked.returncode, 2)
        self.assertIn("[RULE ONTOLOGY-ENTITY-STATUS]", blocked.stderr)
        self.assertIn("Fix:", blocked.stderr)

        allowed = subprocess.run(
            [sys.executable, script, "--db", str(self.db_path), "--target", "worker-02", "--json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(allowed.returncode, 0)
        payload = json.loads(allowed.stdout)
        self.assertTrue(payload["allowed"])
        self.assertEqual(payload["status"], "active")


if __name__ == "__main__":
    unittest.main()

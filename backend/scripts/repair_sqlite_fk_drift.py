#!/usr/bin/env python3
"""
Safe SQLite Historical Foreign-Key Drift Repair CLI.

Never targets or mutates `backend/tutor_app.db`. Always supply an isolated copy path.

Usage:
    python -m backend.scripts.repair_sqlite_fk_drift inspect --db /path/to/copy.db
    python -m backend.scripts.repair_sqlite_fk_drift repair --db /path/to/copy.db
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.app.db.sqlite_drift_repair import (
    SchemaRepairError,
    inspect_sqlite_fk_drift,
    repair_sqlite_fk_drift,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe isolated SQLite FK drift repair CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect SQLite copy for FK drift and orphaned rows.")
    p_insp.add_argument("--db", required=True, help="Path to isolated SQLite database copy.")

    p_rep = sub.add_parser("repair", help="Safely rebuild drifted tables on an isolated copy.")
    p_rep.add_argument("--db", required=True, help="Path to isolated SQLite database copy.")

    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            insp = inspect_sqlite_fk_drift(args.db)
            print(
                json.dumps(
                    {
                        "db_path": str(insp.db_path),
                        "needs_repair": insp.needs_repair,
                        "missing_topics_fk": insp.missing_topics_fk,
                        "missing_quizzes_fk": insp.missing_quizzes_fk,
                        "orphan_issues": [
                            {
                                "table": o.table,
                                "column": o.column,
                                "parent_table": o.parent_table,
                                "orphan_count": o.orphan_count,
                            }
                            for o in insp.orphan_issues
                        ],
                        "drift_messages": list(insp.drift_messages),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "repair":
            res = repair_sqlite_fk_drift(args.db)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "db_path": str(res.db_path),
                        "repaired_tables": list(res.repaired_tables),
                        "pre_row_counts": res.pre_row_counts,
                        "post_row_counts": res.post_row_counts,
                        "foreign_key_violations": res.foreign_key_violations,
                        "integrity_status": res.integrity_status,
                    },
                    indent=2,
                )
            )
            return 0
    except (SchemaRepairError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

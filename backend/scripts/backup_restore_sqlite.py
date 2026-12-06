#!/usr/bin/env python3
"""
SQLite Safe Online Backup, Verification, and Non-Destructive Restore CLI.

Examples:
    python -m backend.scripts.backup_restore_sqlite backup --source backend/tutor_app.db --backup-dir backups/
    python -m backend.scripts.backup_restore_sqlite verify --backup backups/tutor_app_backup_....db
    python -m backend.scripts.backup_restore_sqlite restore --backup backups/tutor_app_backup_....db --dest /tmp/restored.db
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.app.db.backup import (
    BackupRestoreError,
    create_sqlite_backup,
    restore_sqlite_backup,
    verify_sqlite_integrity,
)
from backend.app.db.session import DEFAULT_DB_PATH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safe SQLite online backup, integrity verification, and isolated restore CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bkp = sub.add_parser("backup", help="Create a verified timestamped online SQLite backup.")
    p_bkp.add_argument("--source", default=DEFAULT_DB_PATH, help="Source SQLite database path.")
    p_bkp.add_argument("--backup-dir", default=None, help="Directory for unique timestamped backups.")

    p_ver = sub.add_parser("verify", help="Verify backup integrity and row counts.")
    p_ver.add_argument("--backup", required=True, help="Backup SQLite database path.")

    p_res = sub.add_parser("restore", help="Restore verified backup to an isolated non-existent destination.")
    p_res.add_argument("--backup", required=True, help="Backup SQLite database path.")
    p_res.add_argument("--dest", required=True, help="New isolated destination database path.")

    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            res = create_sqlite_backup(args.source, backup_dir=args.backup_dir)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "backup_path": str(res.backup_path),
                        "created_at_utc": res.created_at_utc,
                        "byte_size": res.byte_size,
                        "sha256": res.sha256,
                        "integrity_status": res.integrity_status,
                        "tables": len(res.table_row_counts),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "verify":
            ver = verify_sqlite_integrity(args.backup)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "file_path": str(ver.file_path),
                        "integrity_status": ver.integrity_status,
                        "foreign_key_issues": ver.foreign_key_issues,
                        "byte_size": ver.byte_size,
                        "sha256": ver.sha256,
                        "table_row_counts": ver.table_row_counts,
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "restore":
            res = restore_sqlite_backup(args.backup, args.dest)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "backup_path": str(res.backup_path),
                        "destination_path": str(res.destination_path),
                        "integrity_status": res.integrity_status,
                        "byte_size": res.byte_size,
                        "sha256": res.sha256,
                        "table_row_counts": res.table_row_counts,
                    },
                    indent=2,
                )
            )
            return 0
    except (BackupRestoreError, FileNotFoundError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

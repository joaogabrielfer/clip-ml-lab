#!/usr/bin/env python3
"""Auditoria e limpeza automática de mídia temporária do Clip ML Lab."""

from __future__ import annotations

import argparse
import json

from storage_guard import get_disk_status, purge_forbidden_media


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita e remove mídias temporárias do Clip ML Lab.")
    parser.add_argument("--dry-run", action="store_true", help="Apenas lista arquivos proibidos sem apagar.")
    args = parser.parse_args()

    res = purge_forbidden_media(dry_run=args.dry_run)
    disk = get_disk_status().to_dict()
    print(json.dumps({"cleanup": res, "disk": disk}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Multi-channel configuration resolver for the Lume ecosystem.

Reads private local channel definitions from `data/channels.json` (gitignored, see
`models/channels.example.json`) and automatically merges `.env` defaults into the
`primary` channel so existing single-channel workflows remain 100% backward compatible.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT

DEFAULT_CHANNEL_ID = "primary"
CHANNELS_CONFIG_PATH = PROJECT_ROOT / "data" / "channels.json"
POLICY_PATH = PROJECT_ROOT / "models" / "lume_policy.json"
VALID_CHANNEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def normalize_channel_id(channel_id: str | None) -> str:
    raw = (channel_id or "").strip().lower()
    if not raw or raw in ("default", "main"):
        return DEFAULT_CHANNEL_ID
    if not VALID_CHANNEL_RE.match(raw):
        raise ValueError(
            f"Invalid channel_id '{channel_id}'. Use lowercase letters, digits, '_' or '-' (1-48 chars)."
        )
    return raw


def load_policy(path: Path | None = None) -> dict[str, Any]:
    """The hot-reloadable policy that the Rust harness also reads."""
    return json.loads((path or POLICY_PATH).read_text(encoding="utf-8"))


def ge60_share() -> float:
    """Minimum share of clips over 60s. The policy file is the only switch; 0 means no target."""
    return float(load_policy().get("min_ge60_share", 0.0))


def channel_rules(channel_id: str | None = None) -> dict[str, Any]:
    """Reach rules for one channel. Channels without evidence of their own have none."""
    return dict((load_policy().get("channel_rules") or {}).get(normalize_channel_id(channel_id)) or {})


def is_own_source(source_channel: str | None, source_channels: list[str]) -> bool:
    """True when a source is one of the speaker's own channels, matched by handle."""
    name = re.sub(r"\W", "", (source_channel or "").lower())
    return bool(name) and name in re.sub(r"\W", "", " ".join(source_channels).lower())


def load_dotenv(root: Path = PROJECT_ROOT) -> dict[str, str]:
    vals: dict[str, str] = {}
    env_path = root / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():
        if k.startswith("CLIP_ML_"):
            vals[k] = v
    return vals


def _primary_from_env(env: dict[str, str]) -> dict[str, Any]:
    src_raw = env.get("CLIP_ML_SOURCE_CHANNELS", "")
    sources = [c.strip() for c in src_raw.split(",") if c.strip()]
    return {
        "channel_id": DEFAULT_CHANNEL_ID,
        "display_name": "Primary Channel",
        "role": "flagship_anchor",
        "platform": "tiktok",
        "profile_url": env.get("CLIP_ML_TIKTOK_PROFILE_URL", "").strip(),
        "source_channels": sources,
        "speaker_query": env.get("CLIP_ML_SPEAKER_QUERY", "").strip(),
        "archive_dir": env.get("CLIP_ML_ARCHIVE_DIR", "").strip(),
        "used_windows_file": env.get("CLIP_ML_USED_WINDOWS_FILE", "").strip(),
        "media_archive_subdir": "",
        "daily_ceiling": 9,
        "min_ge60_share": ge60_share(),
        "active": True,
    }


def load_channels_registry(
    config_path: Path | None = None,
    root: Path = PROJECT_ROOT,
) -> dict[str, dict[str, Any]]:
    env = load_dotenv(root)
    primary = _primary_from_env(env)
    channels: dict[str, dict[str, Any]] = {DEFAULT_CHANNEL_ID: primary}

    cfg_path = config_path or (root / "data" / "channels.json")
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        raw_channels = raw.get("channels") if isinstance(raw, dict) else {}
        if isinstance(raw_channels, dict):
            for cid_raw, entry in raw_channels.items():
                if not isinstance(entry, dict):
                    continue
                cid = normalize_channel_id(cid_raw)
                base = dict(primary) if cid == DEFAULT_CHANNEL_ID else {
                    "channel_id": cid,
                    "display_name": cid,
                    "role": "expansion",
                    "platform": "tiktok",
                    "profile_url": "",
                    "source_channels": [],
                    "speaker_query": "",
                    "archive_dir": "",
                    "used_windows_file": "",
                    "media_archive_subdir": cid,
                    "daily_ceiling": 6,
                    "min_ge60_share": ge60_share(),
                    "active": True,
                }
                for k, v in entry.items():
                    if k == "min_ge60_share":
                        continue  # set by the policy file only
                    if v not in (None, "") or k in ("active", "media_archive_subdir", "source_channels"):
                        base[k] = v
                base["channel_id"] = cid
                if isinstance(base.get("source_channels"), str):
                    base["source_channels"] = [
                        c.strip() for c in base["source_channels"].split(",") if c.strip()
                    ]
                channels[cid] = base
    return channels


def get_channel_config(
    channel_id: str | None = None,
    config_path: Path | None = None,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    cid = normalize_channel_id(channel_id)
    reg = load_channels_registry(config_path=config_path, root=root)
    if cid in reg:
        return reg[cid]
    return {
        "channel_id": cid,
        "display_name": cid,
        "role": "unregistered",
        "platform": "tiktok",
        "profile_url": "",
        "source_channels": [],
        "speaker_query": "",
        "archive_dir": "",
        "used_windows_file": "",
        "media_archive_subdir": "" if cid == DEFAULT_CHANNEL_ID else cid,
        "daily_ceiling": 6,
        "min_ge60_share": ge60_share(),
        "active": False,
    }


def resolve_media_archive_dir(
    channel_id: str | None = None,
    config_path: Path | None = None,
    root: Path = PROJECT_ROOT,
) -> Path | None:
    env = load_dotenv(root)
    base_raw = env.get("CLIP_ML_MEDIA_ARCHIVE_DIR", "").strip()
    if not base_raw:
        return None
    base = Path(base_raw)
    cfg = get_channel_config(channel_id, config_path=config_path, root=root)
    sub = str(cfg.get("media_archive_subdir") or "").strip()
    if not sub:
        return base
    return base / sub


def main() -> int:
    p = argparse.ArgumentParser(description="Inspect configured Lume multi-channel profiles.")
    p.add_argument("--channel", type=str, default=None, help="Get config for one specific channel_id")
    p.add_argument("--config", type=Path, default=None, help="Optional path to channels.json")
    args = p.parse_args()

    if args.channel:
        print(json.dumps(get_channel_config(args.channel, config_path=args.config), indent=2, ensure_ascii=False))
        return 0
    reg = load_channels_registry(config_path=args.config)
    print(json.dumps({"default_channel": DEFAULT_CHANNEL_ID, "channels": reg}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

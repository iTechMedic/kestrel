#!/usr/bin/env python3
"""Fill revision, byte sizes, and sha256 pins in a DeepSeek-V4.1-Flash-1214 manifest from Hugging Face Hub.

Usage:
    python tools/ds4/fill_ds1214_pins.py [--manifest tools/ds4/download_1214.json] [--revision main]
                                         [--dry-run] [--allow-missing]

Reads LFS sha256 (lfs.oid) from the Hub tree API for large files and computes sha256 directly
from the pinned resolve URL for small non-LFS files (such as .json manifests).

Two manifest shapes are filled: a GGUF release's (quants.<quant>.files, its drafter's and vision's files, and the
optional refusal-direction file, all in one repo) and an EXL3 quant's (files, the quant's own repo, plus engram, the
n-gram tables, which live in another repo - DeepSeek's own checkpoint - and keep the revision they were pinned at).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "download_1214.json"
HF_BASE = "https://huggingface.co"
MAX_SMALL_BYTES = 16 * 1024 * 1024


def _headers(token: str | None) -> dict[str, str]:
    h = {"User-Agent": "maya-fill-ds1214-pins/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _http_get(url: str, token: str | None = None, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers=_headers(token))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_commit_sha(repo: str, ref: str = "main", token: str | None = None,
                     http_get=_http_get) -> str:
    url = f"{HF_BASE}/api/models/{repo}?revision={urllib.parse.quote(ref, safe='')}"
    data = json.loads(http_get(url, token=token).decode("utf-8"))
    sha = str(data.get("sha") or "").strip()
    if len(sha) != 40:
        raise RuntimeError(f"{repo}@{ref}: unexpected commit sha {sha!r}")
    return sha


def fetch_tree(repo: str, revision: str, token: str | None = None,
               http_get=_http_get) -> dict[str, dict]:
    url = f"{HF_BASE}/api/models/{repo}/tree/{revision}?recursive=true"
    items = json.loads(http_get(url, token=token).decode("utf-8"))
    out: dict[str, dict] = {}
    for entry in items:
        if entry.get("type") == "file" and entry.get("path"):
            out[entry["path"]] = entry
    return out


def resolve_file_pin(repo: str, revision: str, rel_path: str, entry: dict,
                     token: str | None = None, http_get=_http_get) -> tuple[int, str]:
    lfs = entry.get("lfs")
    if isinstance(lfs, dict) and lfs.get("oid") and lfs.get("size") is not None:
        oid = str(lfs["oid"]).strip().lower()
        size = int(lfs["size"])
        if len(oid) != 64:
            raise RuntimeError(f"{rel_path}: unexpected LFS oid {oid!r}")
        return size, oid
    size = int(entry.get("size") or 0)
    if size > MAX_SMALL_BYTES:
        raise RuntimeError(f"{rel_path}: non-LFS file is {size} bytes (> {MAX_SMALL_BYTES}); cannot hash safely")
    url = f"{HF_BASE}/{repo}/resolve/{revision}/{urllib.parse.quote(rel_path, safe='/')}"
    raw = http_get(url, token=token)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _file_maps(manifest: dict) -> list[tuple[str, dict]]:
    maps: list[tuple[str, dict]] = []
    if isinstance(manifest.get("files"), dict):        # (an EXL3 quant's manifest: its repo's own files)
        maps.append(("files", manifest["files"]))
    for qname, q in (manifest.get("quants") or {}).items():
        if isinstance(q.get("files"), dict):
            maps.append((f"quants.{qname}.files", q["files"]))
        dr = q.get("drafter") or {}
        if isinstance(dr.get("files"), dict):
            maps.append((f"quants.{qname}.drafter.files", dr["files"]))
    vis = manifest.get("vision") or {}
    if isinstance(vis.get("files"), dict):
        maps.append(("vision.files", vis["files"]))
    return maps


def fill_manifest(manifest: dict, ref: str = "main", token: str | None = None,
                  allow_missing: bool = False, http_get=_http_get) -> tuple[dict, list[str], list[str]]:
    repo = manifest["repo"]
    sha = fetch_commit_sha(repo, ref=ref, token=token, http_get=http_get)
    tree = fetch_tree(repo, sha, token=token, http_get=http_get)

    updated: list[str] = []
    missing: list[str] = []
    out = json.loads(json.dumps(manifest))
    out["revision"] = sha

    for _section, fmap in _file_maps(out):
        for rel_path in list(fmap):
            entry = tree.get(rel_path)
            if entry is None:
                missing.append(rel_path)
                continue
            size, digest = resolve_file_pin(repo, sha, rel_path, entry, token=token, http_get=http_get)
            fmap[rel_path] = [size, digest]
            updated.append(rel_path)

    eg = out.get("engram") or {}                       # (the n-gram tables: another repo, a folder of its own, and the
    if isinstance(eg.get("files"), dict) and eg.get("repo"):   #  revision it was pinned at, not this release's ref)
        sha_eg = str(eg.get("revision") or "main")
        tree_eg = fetch_tree(eg["repo"], sha_eg, token=token, http_get=http_get)
        for name in list(eg["files"]):
            rel = f"{eg['folder']}/{name}" if eg.get("folder") else name
            entry = tree_eg.get(rel)
            if entry is None:
                missing.append(f"{eg['repo']}/{rel}")
                continue
            eg["files"][name] = list(resolve_file_pin(eg["repo"], sha_eg, rel, entry, token=token, http_get=http_get))
            updated.append(f"{eg['repo']}/{rel}")

    if missing and not allow_missing:
        raise RuntimeError("Missing files on Hub: " + ", ".join(missing))
    # the refusal-direction file: optional (the release does not wait for it) - pinned when it is on the Hub, its
    # placeholders kept while it is not
    abl = out.get("ablate") or {}
    for name in list(abl.get("files") or {}):
        rel_path = f"{abl.get('folder', 'refusal-directions')}/{name}"
        entry = tree.get(rel_path)
        if entry is None:
            continue
        abl["files"][name] = list(resolve_file_pin(repo, sha, rel_path, entry, token=token, http_get=http_get))
        abl["revision"] = sha
        updated.append(rel_path)
    return out, updated, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fill DeepSeek-V4.1-Flash-1214 pins from Hugging Face Hub.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to download_1214.json")
    ap.add_argument("--revision", default="main", help="Git ref on Hugging Face Hub (default: main)")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved pins without writing the manifest")
    ap.add_argument("--allow-missing", action="store_true", help="Leave missing files as placeholders instead of failing")
    args = ap.parse_args(argv)

    token = os.environ.get("HF_TOKEN") or None
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    filled, updated, missing = fill_manifest(
        manifest, ref=args.revision, token=token, allow_missing=args.allow_missing
    )

    print(f"repo: {filled['repo']} @ {filled['revision']}")
    print(f"updated: {len(updated)} file(s)")
    if missing:
        print(f"missing (kept placeholder): {len(missing)} file(s): {', '.join(missing)}")

    if args.dry_run:
        print(json.dumps(filled, indent=1))
        return 0

    args.manifest.write_text(json.dumps(filled, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Download the SPAC-seq Day4/7/10 Stereo-seq tumour sections.

The processed data behind https://spac.pku-genomics.org/ is served from an
Aliyun share. Each (sample, asset) pair is a separate share id, so the flow is:

    1. POST /spac/download/spatial/pageInfo (type=3) -> six samples, each with
       one share id per asset (transcriptome, perturbation, cellType, ...)
    2. POST /v2/share_link/get_share_token -> short lived token (2 h)
    3. POST /v2/file/list -> item metadata plus a signed download_url

Download urls expire, so the token/list step is repeated per file right before
fetching it, and curl resumes partial files with ``-C -``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

SPAC_API = "https://spac.pku-genomics.org/spac/download/spatial/pageInfo"
ALIYUN = "https://bj21400.api.aliyunfile.com/v2"

# Asset keys in the manifest that point at a share id worth downloading.
ASSETS = ("transcriptome", "perturbation", "cellType", "cluster", "mapping", "hAndE")


def _post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def _post_form(url: str, payload: dict) -> dict:
    body = "&".join(f"{k}={v}" for k, v in payload.items()).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def fetch_manifest() -> list[dict]:
    """Return the six Stereo-seq timepoint records (type=3)."""
    data = _post_form(SPAC_API, {"type": 3, "page": 1, "limit": 100})
    if data.get("status") != 600200:
        raise RuntimeError(f"unexpected API status: {data.get('status')}")
    records = data["data"]["records"]
    return sorted(records, key=lambda r: r["id"])


def resolve_share(share_id: str) -> list[dict]:
    """Resolve a share id to its file items (name, size, signed url)."""
    token = _post_json(
        f"{ALIYUN}/share_link/get_share_token",
        {"share_id": share_id, "share_pwd": ""},
    )["share_token"]
    listing = _post_json(
        f"{ALIYUN}/file/list",
        {
            "limit": 100,
            "marker": "",
            "share_id": share_id,
            "parent_file_id": "root",
            "fields": "user_name,dir_size,url,content_type,upload_id,"
            "crc64_hash,revision_id,description",
            "url_expire_sec": 7200,
        },
        headers={"x-share-token": token},
    )
    return [it for it in listing.get("items", []) if it.get("type") == "file"]


def download(url: str, dest: Path) -> None:
    """Fetch url to dest, resuming if a partial file is already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "5",
           "-C", "-", "-o", str(dest), url]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", required=True,
                    help="destination root; files land in <out_dir>/raw/<sample>/")
    ap.add_argument("--assets", nargs="*", default=list(ASSETS),
                    help=f"asset keys to fetch (default: {' '.join(ASSETS)})")
    ap.add_argument("--samples", nargs="*", default=None,
                    help="restrict to these sample names (default: all six)")
    ap.add_argument("--dry_run", action="store_true",
                    help="resolve sizes and write the manifest, download nothing")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    records = fetch_manifest()
    if args.samples:
        wanted = set(args.samples)
        records = [r for r in records if r["name"] in wanted]
    print(f"{len(records)} samples: {', '.join(r['name'] for r in records)}")

    manifest: list[dict] = []
    total_bytes = 0
    for rec in records:
        sample = rec["name"]
        for asset in args.assets:
            share_id = rec.get(asset)
            if not isinstance(share_id, str) or not share_id:
                print(f"  [skip] {sample}/{asset}: no share id")
                continue
            try:
                items = resolve_share(share_id)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"  [fail] {sample}/{asset}: {exc}")
                continue
            for item in items:
                name = item["name"]
                size = int(item.get("size") or 0)
                total_bytes += size
                dest = raw_dir / sample / asset / name
                manifest.append({
                    "sample": sample,
                    "day": int(sample.split("_")[0].replace("Day", "")),
                    "replicate": sample.split("_")[1],
                    "asset": asset,
                    "share_id": share_id,
                    "file_name": name,
                    "size_bytes": size,
                    "path": str(dest.relative_to(out_root)),
                    "platform": rec.get("platform", "").strip(),
                    "library": rec.get("library"),
                })
                print(f"  {sample}/{asset}: {name} ({size / 1e6:.1f} MB)")
                if args.dry_run:
                    continue
                if dest.exists() and size and dest.stat().st_size == size:
                    print("    already complete, skipping")
                    continue
                download(item["download_url"], dest)

    manifest_path = out_root / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n{len(manifest)} files, {total_bytes / 1e9:.2f} GB total")
    print(f"manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

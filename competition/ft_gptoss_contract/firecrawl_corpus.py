"""Firecrawl v2 live crawler for real-world public API / webhook / schema documentation.

Reads FIRECRAWL_API_KEY only from the local `.env` file (never prints or commits keys).
Saves scraped markdown, exact URLs, SHA-256 content hashes, and Firecrawl credit usage into
`competition/artifacts/firecrawl_corpus_manifest.json` (plus full markdown cache in `/tmp` or `--cache-dir`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"

# 6 strictly disjoint train ecosystems + 4 strictly held-out real-web eval ecosystems
ECOSYSTEM_URLS: dict[str, dict[str, Any]] = {
    # --- 6 TRAIN ECOSYSTEMS ---
    "stripe": {
        "split": "train",
        "urls": [
            "https://docs.stripe.com/api/payment_intents/object",
            "https://docs.stripe.com/api/charges/object",
        ],
    },
    "github": {
        "split": "train",
        "urls": [
            "https://docs.github.com/en/webhooks/webhook-events-and-payloads",
            "https://docs.github.com/en/rest/issues/issues",
        ],
    },
    "cloudflare": {
        "split": "train",
        "urls": [
            "https://developers.cloudflare.com/dns/manage-dns-records/reference/dns-record-types/",
            "https://developers.cloudflare.com/api/resources/dns/subresources/records/models/record/",
        ],
    },
    "slack": {
        "split": "train",
        "urls": [
            "https://api.slack.com/types/event",
            "https://api.slack.com/methods/chat.postMessage",
        ],
    },
    "twilio": {
        "split": "train",
        "urls": [
            "https://www.twilio.com/docs/messaging/api/message-resource",
            "https://www.twilio.com/docs/messaging/guides/webhook-request",
        ],
    },
    "discord": {
        "split": "train",
        "urls": [
            "https://discord.com/developers/docs/resources/webhook",
            "https://discord.com/developers/docs/resources/message",
        ],
    },
    # --- 4 STRICTLY HELD-OUT EVAL ECOSYSTEMS (real_web_eval) ---
    "gitlab": {
        "split": "eval",
        "urls": [
            "https://docs.gitlab.com/user/project/integrations/webhook_events/",
            "https://docs.gitlab.com/api/issues/",
        ],
    },
    "pagerduty": {
        "split": "eval",
        "urls": [
            "https://developer.pagerduty.com/docs/events-api-v2-overview",
            "https://developer.pagerduty.com/docs/webhooks-overview",
        ],
    },
    "linear": {
        "split": "eval",
        "urls": [
            "https://linear.app/developers/webhooks",
            "https://linear.app/developers/graphql",
        ],
    },
    "datadog": {
        "split": "eval",
        "urls": [
            "https://docs.datadoghq.com/api/latest/events/",
            "https://docs.datadoghq.com/api/latest/monitors/",
        ],
    },
}


def _load_firecrawl_key(env_path: Path) -> str:
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.replace("export ", "").strip() == "FIRECRAWL_API_KEY":
            return v.strip().strip("\"'")
    raise RuntimeError(f"FIRECRAWL_API_KEY not found in {env_path}")


def scrape_url(url: str, api_key: str, timeout: int = 60) -> dict[str, Any]:
    payload = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8")
    req = urllib.request.Request(
        FIRECRAWL_SCRAPE_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "OSSContract-Firecrawl/2.0",
        },
        method="POST",
    )
    t0 = time.monotonic()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 2)
                data = body.get("data") or {}
                md = data.get("markdown") or ""
                meta = data.get("metadata") or {}
                credits_used = meta.get("creditsUsed") or body.get("creditsUsed") or 1
                return {
                    "ok": bool(body.get("success") and len(md) > 100),
                    "url": url,
                    "title": meta.get("title") or "",
                    "status_code": meta.get("statusCode") or resp.status,
                    "credits_used": int(credits_used),
                    "elapsed_s": elapsed,
                    "markdown_chars": len(md),
                    "sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
                    "markdown": md,
                }
        except urllib.error.HTTPError as e:
            err_msg = f"HTTP {e.code}"
            if attempt < 2 and e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"ok": False, "url": url, "error": err_msg, "credits_used": 0, "markdown": ""}
        except Exception as e:
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"ok": False, "url": url, "error": str(e)[:120], "credits_used": 0, "markdown": ""}
    return {"ok": False, "url": url, "error": "exhausted", "credits_used": 0, "markdown": ""}


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl 10 public API ecosystems via Firecrawl v2.")
    parser.add_argument("--env", type=Path, default=Path("/Users/zereraz/halo-private/.env"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/firecrawl_ossc_cache"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("competition/artifacts/firecrawl_corpus_manifest.json"),
    )
    args = parser.parse_args()

    api_key = _load_firecrawl_key(args.env)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "api_endpoint": FIRECRAWL_SCRAPE_URL,
        "total_pages_attempted": 0,
        "total_pages_ok": 0,
        "total_credits_used": 0,
        "ecosystems": {},
    }

    for eco, spec in ECOSYSTEM_URLS.items():
        eco_entries = []
        for idx, url in enumerate(spec["urls"]):
            manifest["total_pages_attempted"] += 1
            res = scrape_url(url, api_key)
            md = res.pop("markdown", "")
            if res["ok"]:
                manifest["total_pages_ok"] += 1
                manifest["total_credits_used"] += res["credits_used"]
                md_path = args.cache_dir / f"{eco}_{idx}.md"
                md_path.write_text(md, encoding="utf-8")
                # Keep a compact, clean snippet of the doc header/schema for grounding & provenance
                lines = [ln.strip() for ln in md.splitlines() if ln.strip()]
                res["snippet"] = "\n".join(lines[:25])[:1200]
            eco_entries.append(res)
            print(
                f"[firecrawl] {eco} ({spec['split']}) ok={res['ok']} chars={res.get('markdown_chars', 0)} "
                f"credits={res.get('credits_used', 0)} url={url}",
                flush=True,
            )
            time.sleep(0.3)
        manifest["ecosystems"][eco] = {"split": spec["split"], "pages": eco_entries}

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[firecrawl] DONE: ok={manifest['total_pages_ok']}/{manifest['total_pages_attempted']} "
        f"credits={manifest['total_credits_used']} manifest={args.manifest}",
        flush=True,
    )


if __name__ == "__main__":
    main()

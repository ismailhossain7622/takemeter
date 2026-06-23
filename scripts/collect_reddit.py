#!/usr/bin/env python3
"""
Collect raw candidate posts/comments from r/nba via Reddit's PUBLIC JSON endpoints.

No authentication, no API key, public content only. Reddit exposes a JSON view of any
listing by appending `.json` to the URL. We pull both submission self-text and comment
bodies, because the discourse-quality variance we care about lives mostly in comments.

Output: data/raw_candidates.csv with columns:
    text, source, permalink, score, prelabel, prelabeled, notes, label

`label` is left BLANK on purpose — you fill it during annotation (Milestone 3).
`prelabel`/`prelabeled` are filled later by scripts/prelabel.py if you choose to.

Usage:
    python scripts/collect_reddit.py --target 260
    python scripts/collect_reddit.py --target 260 --subreddit nba --listings hot top
"""
import argparse
import csv
import html
import re
import ssl
import sys
import time
import urllib.request

UA = "TakeMeter-collector/1.0 (educational project; contact via github)"

# macOS system Python often ships without installed CA certs, which breaks HTTPS to
# Reddit. Prefer certifi's bundle if present; otherwise fall back to an unverified
# context (fine for reading PUBLIC content, with a warning).
try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()
    try:
        SSL_CTX.check_hostname = False
        SSL_CTX.verify_mode = ssl.CERT_NONE
        print("! certifi not found — using UNVERIFIED SSL (ok for public reads).",
              file=sys.stderr)
    except Exception:
        pass
# Heuristic length bounds: drop one-word noise and giant copy-pasted walls.
MIN_CHARS = 15
MAX_CHARS = 700


# Populated by maybe_oauth() if --oauth is used. When set, requests go to
# oauth.reddit.com with a Bearer token, which is NOT IP-blocked like the public .json
# endpoints often are from cloud/datacenter/flagged networks.
_TOKEN = {"value": None}


def maybe_oauth(client_id, client_secret):
    """Application-only OAuth (client_credentials). Needs a free Reddit 'script' app:
    https://www.reddit.com/prefs/apps -> create app -> type 'script'.
    Pass --client-id and --client-secret (or set env REDDIT_ID / REDDIT_SECRET)."""
    import base64
    import json
    auth = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    body = b"grant_type=client_credentials"
    req = urllib.request.Request(
        "https://www.reddit.com/api/v1/access_token", data=body,
        headers={"Authorization": f"Basic {auth}", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20, context=SSL_CTX) as r:
        tok = json.load(r)["access_token"]
    _TOKEN["value"] = tok
    print("OAuth token acquired — using oauth.reddit.com.")


def fetch_json(url, retries=3):
    """GET a Reddit JSON URL. Uses OAuth host+token if available, else public .json."""
    if _TOKEN["value"]:
        url = url.replace("https://www.reddit.com", "https://oauth.reddit.com")
        url = url.replace("https://old.reddit.com", "https://oauth.reddit.com")
    headers = {"User-Agent": UA}
    if _TOKEN["value"]:
        headers["Authorization"] = f"Bearer {_TOKEN['value']}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20, context=SSL_CTX) as r:
                import json
                return json.load(r)
        except Exception as e:  # noqa: BLE401 - best-effort scraper
            wait = 2 * (attempt + 1)
            print(f"  ! {e} (retry in {wait}s)", file=sys.stderr)
            time.sleep(wait)
    return None


def clean(text):
    if not text:
        return ""
    text = html.unescape(text)
    text = text.replace("&#x200B;", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_usable(text):
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return False
    low = text.lower()
    if low in ("[deleted]", "[removed]"):
        return False
    if low.startswith("http") or "i am a bot" in low:
        return False
    return True


def walk_comments(node, out, permalink_base):
    """Recursively pull comment bodies from a Reddit comment tree."""
    if not isinstance(node, dict):
        return
    data = node.get("data", {})
    body = clean(data.get("body", ""))
    if is_usable(body):
        out.append({
            "text": body,
            "source": "comment",
            "permalink": permalink_base + data.get("id", ""),
            "score": data.get("score", 0),
        })
    replies = data.get("replies")
    if isinstance(replies, dict):
        for child in replies.get("data", {}).get("children", []):
            walk_comments(child, out, permalink_base)


def collect(subreddit, listings, target):
    candidates = []
    seen = set()

    for listing in listings:
        if len(candidates) >= target:
            break
        # `t=month` widens the top listing; ignored by hot/new but harmless.
        url = f"https://www.reddit.com/r/{subreddit}/{listing}.json?limit=40&t=month"
        print(f"Fetching listing: {url}")
        data = fetch_json(url)
        if not data:
            continue
        posts = data.get("data", {}).get("children", [])

        for post in posts:
            if len(candidates) >= target:
                break
            pd = post.get("data", {})

            # 1) the submission self-text itself
            self_text = clean(pd.get("selftext", ""))
            title = clean(pd.get("title", ""))
            blob = (title + ". " + self_text).strip(". ")
            if is_usable(blob) and blob not in seen:
                seen.add(blob)
                candidates.append({
                    "text": blob, "source": "post",
                    "permalink": "https://reddit.com" + pd.get("permalink", ""),
                    "score": pd.get("score", 0),
                })

            # 2) dive into that post's comments (richest source of variance)
            cmt_url = "https://www.reddit.com" + pd.get("permalink", "") + ".json?limit=50"
            print(f"  -> comments of: {title[:60]!r}")
            cdata = fetch_json(cmt_url)
            time.sleep(1.5)  # be polite to Reddit
            if not cdata or len(cdata) < 2:
                continue
            comment_bucket = []
            for child in cdata[1].get("data", {}).get("children", []):
                walk_comments(child, comment_bucket, "https://reddit.com/comments/")
            for c in comment_bucket:
                if len(candidates) >= target:
                    break
                if c["text"] not in seen:
                    seen.add(c["text"])
                    candidates.append(c)

    return candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subreddit", default="nba")
    ap.add_argument("--listings", nargs="+", default=["hot", "top"])
    ap.add_argument("--target", type=int, default=260)
    ap.add_argument("--out", default="data/raw_candidates.csv")
    ap.add_argument("--oauth", action="store_true",
                    help="Use Reddit OAuth (reliable from blocked networks).")
    ap.add_argument("--client-id", default=None)
    ap.add_argument("--client-secret", default=None)
    args = ap.parse_args()

    if args.oauth:
        import os
        cid = args.client_id or os.environ.get("REDDIT_ID")
        sec = args.client_secret or os.environ.get("REDDIT_SECRET")
        if not (cid and sec):
            sys.exit("--oauth needs --client-id/--client-secret or REDDIT_ID/REDDIT_SECRET")
        maybe_oauth(cid, sec)

    print(f"Collecting up to {args.target} candidates from r/{args.subreddit} ...")
    rows = collect(args.subreddit, args.listings, args.target)
    print(f"\nCollected {len(rows)} usable candidates.")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "source", "permalink", "score",
                    "prelabel", "prelabeled", "notes", "label"])
        for r in rows:
            w.writerow([r["text"], r["source"], r["permalink"], r["score"],
                        "", "false", "", ""])

    print(f"Wrote {args.out}. Next: pre-label (optional) then annotate the `label` column.")


if __name__ == "__main__":
    main()

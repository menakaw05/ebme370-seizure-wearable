#!/usr/bin/env python3
"""List / download SeizeIT2 (OpenNeuro ds005873) over HTTPS, no aws CLI needed.

The dataset lives in the public bucket s3://openneuro.org/ds005873/, which is
also reachable as https://s3.amazonaws.com/openneuro.org/... (standard library
only).

    # total size, per-subject sizes, file types
    python scripts/seizeit2_fetch.py summary

    # all files of a few subjects (+ top-level metadata)
    python scripts/seizeit2_fetch.py get ~/data/seizeit2/ds005873 --subjects sub-013 sub-037

    # everything (117 GB; check disk space first)
    python scripts/seizeit2_fetch.py get ~/data/seizeit2/ds005873 --subjects $(seq -f 'sub-%03g' 1 125)

Keep the data outside the repo.
"""

import argparse
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds005873/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
METADATA = (".json", ".tsv", ".md", ".txt", "README", "CHANGES")


def list_objects(prefix=PREFIX):
    """All (key, size) under prefix, following continuation tokens."""
    token, out = None, []
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        url = f"{BUCKET}?{urllib.parse.urlencode(q)}"
        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        for c in root.findall("s3:Contents", NS):
            out.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        if root.find("s3:IsTruncated", NS).text != "true":
            return out
        token = root.find("s3:NextContinuationToken", NS).text


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def summary(objects):
    total = sum(s for _, s in objects)
    print(f"{len(objects)} files, {human(total)} total")
    by_ext = Counter()
    for k, s in objects:
        by_ext[Path(k).suffix or Path(k).name] += s
    print("by type: " + ", ".join(f"{e} {human(s)}" for e, s in by_ext.most_common(8)))
    by_sub = defaultdict(int)
    for k, s in objects:
        m = re.match(rf"{PREFIX}(sub-\d+)/", k)
        if m:
            by_sub[m.group(1)] += s
    sizes = sorted(by_sub.values())
    print(f"{len(by_sub)} subjects, per subject: min {human(sizes[0])}, "
          f"median {human(sizes[len(sizes) // 2])}, max {human(sizes[-1])}")
    return by_sub


def fetch(key, size, out, tries=4, timeout=60):
    """Download one object with a timeout and retries; skip if already complete."""
    if out.exists() and out.stat().st_size == size:
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(f"{BUCKET}/{urllib.parse.quote(key)}",
                                        timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            if tmp.stat().st_size == size:
                tmp.replace(out)
                return "ok"
        except OSError:
            time.sleep(2 * (attempt + 1))
    return "failed"


def get(objects, dest, subjects, workers=16, all_metadata=False):
    """Files of `subjects` + top-level metadata (+ every subject's json/tsv if
    all_metadata; that is ~14k small requests and S3 may throttle them)."""
    dest = Path(dest).expanduser()
    top_level = [(k, s) for k, s in objects if "/" not in k[len(PREFIX):]]
    wanted = top_level + [
        (k, s) for k, s in objects
        if any(f"/{sub}/" in k for sub in subjects)
        or (all_metadata and k.endswith(METADATA) and "/" in k[len(PREFIX):])]
    print(f"downloading {len(wanted)} files, {human(sum(s for _, s in wanted))} -> {dest}",
          flush=True)
    status = Counter()
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(fetch, k, s, dest / k[len(PREFIX):]): (k, s)
                for k, s in wanted}
        for i, job in enumerate(as_completed(jobs), 1):
            k, s = jobs[job]
            status[job.result()] += 1
            if job.result() == "failed":
                print(f"  FAILED {k}", flush=True)
            if s > 5e6 or i % 1000 == 0:
                print(f"  {i}/{len(wanted)} {k[len(PREFIX):]} ({human(s)})", flush=True)
    print(f"done: {dict(status)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("summary")
    g = sp.add_parser("get")
    g.add_argument("dest")
    g.add_argument("--subjects", nargs="+", required=True)
    g.add_argument("--all-metadata", action="store_true",
                   help="also fetch every subject's json/tsv (many small requests)")
    args = ap.parse_args()
    objects = list_objects()
    if args.cmd == "summary":
        summary(objects)
    else:
        get(objects, args.dest, args.subjects, all_metadata=args.all_metadata)


if __name__ == "__main__":
    sys.exit(main())

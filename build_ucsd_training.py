"""Turn the UCSD Steam data (australian_users_items + steam_games) into training rows.

Each eligible user's played games are split into a history and held-out targets.
Held-out games played at least --pos-hours are positives; unowned catalog games
are negatives. Features match the review pipeline: content_score,
feature_overlap, log_history_hours, feature_count (plus content_pct, the
within-user percentile used by train_model.py). Popularity is not included.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import csv
import gzip
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path

from recommend import game_features

FIELDS = ["user_id", "appid", "content_score", "content_pct", "feature_overlap",
          "log_history_hours", "feature_count", "label", "target_hours"]


def read_records(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield ast.literal_eval(line)


def load_catalog(path: Path) -> dict[str, list[str]]:
    catalog = {}
    for game in read_records(path):
        appid = str(game.get("id") or "").strip()
        if not appid:
            continue
        features = game_features({"genres": "|".join(game.get("genres") or []),
                                  "tags": "|".join(game.get("tags") or [])})
        if features:
            catalog[appid] = features
    return catalog


def percentiles(values: list[float]) -> list[float]:
    ordered = sorted(values)
    n = len(values)
    return [((bisect.bisect_left(ordered, v) + bisect.bisect_right(ordered, v) - 1) / 2) / max(1, n - 1)
            for v in values]


def build(users_path: Path, games_path: Path, args) -> tuple[list[dict], dict]:
    print("Loading game metadata...", flush=True)
    catalog = load_catalog(games_path)
    frequency = Counter(f for feats in catalog.values() for f in feats)
    idf = {f: 1 / math.log1p(c + 1) for f, c in frequency.items()}

    libraries = {}
    print(f"Loaded {len(catalog):,} games. Reading user libraries...", flush=True)
    for count, u in enumerate(read_records(users_path), 1):
        libraries.setdefault(str(u["user_id"]), {
            str(i["item_id"]): float(i.get("playtime_forever") or 0) / 60
            for i in u.get("items") or [] if str(i["item_id"]) in catalog})
        if count % 5000 == 0:
            print(f"Read {count:,} library records.", flush=True)
    users = sorted(libraries.items())
    owners = Counter(a for _, items in users for a in items)
    pool = sorted(catalog)
    cumulative = list(accumulate(owners[a] + 1 for a in pool)) if args.negatives == "popular" else None

    rng = random.Random(args.seed)
    rng.shuffle(users)
    rows, stats = [], Counter()
    print(f"Building training rows for up to {len(users):,} libraries...", flush=True)
    for position, (user_id, items) in enumerate(users, 1):
        if position % 5000 == 0:
            print(f"Processing library {position:,}/{len(users):,}, {len(rows):,} rows so far.", flush=True)
        if args.max_users and stats["users"] >= args.max_users:
            break
        played = sorted(a for a, h in items.items() if h > 0)
        if len(played) < args.min_played:
            stats["skipped_users"] += 1
            continue
        rng.shuffle(played)
        n_target = max(1, round(len(played) * args.target_fraction))
        targets, history = played[:n_target], played[n_target:]
        positives = [a for a in targets if items[a] >= args.pos_hours]
        if not positives:
            stats["users_without_positive"] += 1
            continue

        profile = defaultdict(float)
        for appid in history:
            for f in catalog[appid]:
                profile[f] += math.log1p(items[appid]) * idf[f]
        history_features = set(profile)
        log_hours = math.log1p(sum(items[a] for a in history))

        negatives, need, tries = [], len(positives) * args.neg_per_pos, 0
        while len(negatives) < need and tries < need * 50:
            tries += 1
            appid = rng.choices(pool, cum_weights=cumulative)[0] if cumulative is not None else rng.choice(pool)
            if appid not in items and appid not in negatives:
                negatives.append(appid)

        uid = hashlib.sha256(user_id.encode()).hexdigest()[:16]
        user_rows = []
        for appid, label in [(a, 1) for a in positives] + [(a, 0) for a in negatives]:
            feats = catalog[appid]
            user_rows.append({
                "user_id": uid, "appid": appid,
                "content_score": sum(profile.get(f, 0.0) for f in feats),
                "feature_overlap": len(history_features & set(feats)) / len(feats),
                "log_history_hours": log_hours,
                "feature_count": math.log1p(len(feats)),
                "label": label,
                "target_hours": round(items[appid], 3) if label else 0,
            })
        for row, pct in zip(user_rows, percentiles([r["content_score"] for r in user_rows])):
            row["content_pct"] = pct
        rows.extend(user_rows)
        stats["users"] += 1
        stats["positives"] += len(positives)
        stats["negatives"] += len(negatives)
    stats["catalog_games"] = len(catalog)
    return rows, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, default=Path("data/ucsd/australian_users_items.json.gz"))
    parser.add_argument("--games", type=Path, default=Path("data/ucsd/steam_games.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/ucsd/ucsd_training.csv.gz"))
    parser.add_argument("--manifest", type=Path, default=Path("results/ucsd/ucsd_training.manifest.json"))
    parser.add_argument("--min-played", type=int, default=5, help="minimum played games with metadata")
    parser.add_argument("--target-fraction", type=float, default=0.2)
    parser.add_argument("--pos-hours", type=float, default=10.0)
    parser.add_argument("--neg-per-pos", type=int, default=2)
    parser.add_argument("--negatives", choices=("popular", "uniform"), default="popular")
    parser.add_argument("--max-users", type=int, default=0, help="0 means all eligible users")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows, stats = build(args.users, args.games, args)
    print(f"Writing {len(rows):,} rows to {args.output}...", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    if args.output.suffix == ".gz":
        with gzip.GzipFile(args.output, "wb", mtime=0) as handle:
            handle.write(data)
    else:
        args.output.write_bytes(data)
    manifest = {"settings": {k: str(v) for k, v in vars(args).items()}, "stats": stats,
                "sha256": hashlib.sha256(data).hexdigest()}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

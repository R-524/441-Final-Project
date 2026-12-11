"""Check the Steam review dataset splits and write a summary report.

Checks each split's histories/targets for missing values, duplicates, catalog
coverage, label values, time order (history before target, no target game in
history) and user overlap between splits. If the holdout files are present,
their SHA-256 must match data/steam_reviews/development/splits/manifest.json.
Exits with status 1 if any check fails.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from recommend import game_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "steam_reviews"
SPLITS = DATA / "development" / "splits"
SPLIT_NAMES = ("train", "validation", "holdout_test")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def day(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()


def check_split(name: str, catalog: dict, problems: list[str]) -> dict:
    histories = read(SPLITS / name / "histories.csv")
    targets = read(SPLITS / name / "targets.csv")
    for label, rows in (("histories", histories), ("targets", targets)):
        if any(v is None or not v.strip() for r in rows for v in r.values()):
            problems.append(f"{name}/{label}: empty cells")
        if len({(r["user_id"], r["appid"]) for r in rows}) != len(rows):
            problems.append(f"{name}/{label}: duplicate user-game rows")
        missing = {r["appid"] for r in rows} - set(catalog)
        if missing:
            problems.append(f"{name}/{label}: AppIDs missing from catalog {sorted(missing)}")

    target_by_user = {r["user_id"]: r for r in targets}
    if len(target_by_user) != len(targets):
        problems.append(f"{name}: more than one target per user")
    if any(r["label"] not in ("0", "1") for r in targets):
        problems.append(f"{name}: label outside {{0, 1}}")
    history_users = Counter(r["user_id"] for r in histories)
    if set(history_users) != set(target_by_user):
        problems.append(f"{name}: users with history do not match users with a target")
    for r in histories:
        target = target_by_user.get(r["user_id"])
        if target and int(r["timestamp"]) >= int(target["timestamp"]):
            problems.append(f"{name}: history review not before target review")
            break
        if target and r["appid"] == target["appid"]:
            problems.append(f"{name}: target game also in history")
            break
    if any(int(r["playtime_at_review"]) < 0 for r in histories):
        problems.append(f"{name}: negative playtime")

    stamps = [int(r["timestamp"]) for r in histories + targets]
    playtime = sorted(int(r["playtime_at_review"]) for r in histories)
    labels = Counter(r["label"] for r in targets)
    return {
        "users": len(target_by_user),
        "history_rows": len(histories),
        "target_rows": len(targets),
        "positive": labels["1"],
        "negative": labels["0"],
        "history_games_per_user": dict(sorted(Counter(history_users.values()).items())),
        "history_playtime_hours": {"min": playtime[0] / 60, "median": playtime[len(playtime) // 2] / 60,
                                   "max": playtime[-1] / 60},
        "date_range_utc": [day(min(stamps)), day(max(stamps))],
        "target_games": len({r["appid"] for r in targets}),
        "users_set": set(target_by_user),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "data_check.json")
    args = parser.parse_args()

    problems: list[str] = []
    catalog = {g["appid"]: g for g in read(DATA / "games_catalog.csv")}
    sellers = read(DATA / "top_sellers.csv")
    manifest = json.loads((SPLITS / "manifest.json").read_text())

    feature_counts = {a: len(game_features(g)) for a, g in catalog.items()}
    report = {
        "catalog": {
            "games": len(catalog),
            "empty_genres": sum(not g["genres"].strip() for g in catalog.values()),
            "empty_tags": sum(not g["tags"].strip() for g in catalog.values()),
            "empty_categories": sum(not g["categories"].strip() for g in catalog.values()),
            "tag_sources": dict(Counter(g["tag_source"] for g in catalog.values())),
            "games_with_fewer_than_10_features": {catalog[a]["name"]: n for a, n in feature_counts.items() if n < 10},
            "top_sellers_match_catalog": {r["appid"] for r in sellers} == set(catalog),
            "top_sellers_snapshot_utc": sorted({r["snapshot_utc"] for r in sellers}),
        },
        "splits": {},
        "holdout": {},
    }

    present = []
    for name in SPLIT_NAMES:
        if not (SPLITS / name / "targets.csv").exists():
            continue
        if name == "holdout_test":
            for file in ("histories.csv", "targets.csv"):
                actual = hashlib.sha256((SPLITS / name / file).read_bytes()).hexdigest()
                ok = actual == manifest["split_file_sha256"][f"{name}/{file}"]
                report["holdout"][file] = "sha256 matches manifest" if ok else "SHA-256 MISMATCH"
                if not ok:
                    problems.append(f"{name}/{file}: SHA-256 does not match manifest")
        report["splits"][name] = check_split(name, catalog, problems)
        present.append(name)
        expected = manifest["statistics"].get(name)
        got = report["splits"][name]
        if expected and (expected["users"], expected["positive"], expected["negative"]) != (
                got["users"], got["positive"], got["negative"]):
            problems.append(f"{name}: counts differ from manifest")
    if "holdout_test" not in present:
        report["holdout"]["status"] = "not in repository; expected SHA-256 listed in splits/manifest.json"

    overlaps = {}
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            n = len(report["splits"][a]["users_set"] & report["splits"][b]["users_set"])
            overlaps[f"{a} & {b}"] = n
            if n:
                problems.append(f"{n} users appear in both {a} and {b}")
    report["user_overlap"] = overlaps
    for split in report["splits"].values():
        split.pop("users_set")
    report["problems"] = problems

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nALL CHECKS PASSED" if not problems else f"\n{len(problems)} PROBLEM(S) FOUND")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

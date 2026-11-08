"""Prepare a blinded rating sheet and export completed judgments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from recommend import game_features, popularity_scores, read_csv, score_games

ROOT = Path(__file__).resolve().parent
RATING_FIELDS = ["order", "appid", "name", "genres", "tags", "store_url", "relevance", "notes"]
SNAPSHOT_FILES = ("games_catalog.csv", "interactions.csv", "top_sellers.csv")


def select_candidates(games, history, sellers, per_source=10, seed=42):
    if per_source < 1:
        raise ValueError("--per-source must be positive.")
    catalog = {game["appid"]: game for game in games}
    if len(catalog) != len(games):
        raise ValueError("Catalog contains duplicate AppIDs.")
    if not history:
        raise ValueError("No history found for this user.")
    owned = {row["appid"] for row in history}
    eligible = sorted(
        appid for appid, game in catalog.items()
        if appid not in owned and appid.isdigit() and game.get("name", "").strip() and game_features(game)
    )
    count = 3 * per_source
    if len(eligible) < count:
        raise ValueError(f"Need {count} unowned games with metadata; found {len(eligible)}. Collect more games first.")

    content = score_games(sorted(history, key=lambda row: row["appid"]), [catalog[key] for key in sorted(catalog)])
    popularity = popularity_scores(sellers)
    selected = {}
    # Popularity gets first choice; content takes the next best distinct games.
    for source, scores in (("popularity", popularity), ("content", content)):
        ranked = sorted(eligible, key=lambda appid: (-scores.get(appid, 0), appid))
        picks = [appid for appid in ranked if appid not in selected and scores.get(appid, 0) > 0][:per_source]
        selected.update({appid: source for appid in picks})
    rng = random.Random(seed)
    remaining = [appid for appid in eligible if appid not in selected]
    for appid in rng.sample(remaining, per_source):
        selected[appid] = "random"
    remaining = [appid for appid in eligible if appid not in selected]
    for appid in rng.sample(remaining, count - len(selected)):
        selected[appid] = "random_fill"
    order = list(selected)
    rng.shuffle(order)
    assignments = [
        {"appid": appid, "source": selected[appid], "content_score": content[appid],
         "popularity_score": popularity.get(appid, 0)}
        for appid in order
    ]
    return assignments, len(eligible)


def rating_row(game, order):
    return {
        "order": str(order), "appid": game["appid"], "name": game["name"],
        "genres": game.get("genres", ""), "tags": game.get("tags", ""),
        "store_url": f"https://store.steampowered.com/app/{game['appid']}/",
        "relevance": "", "notes": "",
    }


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_session(data_dir, output_dir, user_id, participant_id, split="train", per_source=10, seed=42):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", participant_id):
        raise ValueError("Use a participant alias such as pilot-01, not a SteamID.")
    if split not in ("train", "validation", "test"):
        raise ValueError("Split must be train, validation, or test.")
    games = read_csv(data_dir / "games_catalog.csv")
    history = [row for row in read_csv(data_dir / "interactions.csv") if row["user_id"] == user_id]
    sellers = read_csv(data_dir / "top_sellers.csv")
    assignments, eligible_count = select_candidates(games, history, sellers, per_source, seed)
    catalog = {game["appid"]: game for game in games}
    rows = [rating_row(catalog[item["appid"]], i) for i, item in enumerate(assignments, 1)]
    history = [{**row, "user_id": participant_id} for row in history]

    # Never overwrite a participant's ratings or silently replace their snapshot.
    output_dir.mkdir(parents=True, exist_ok=False)
    snapshot = output_dir / "snapshot"
    snapshot.mkdir()
    write_csv(snapshot / "games_catalog.csv", games)
    write_csv(snapshot / "interactions.csv", history)
    write_csv(snapshot / "top_sellers.csv", sellers, list(sellers[0]) if sellers else ["appid", "rank"])
    write_csv(output_dir / "ratings.csv", rows, RATING_FIELDS)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "participant_id": participant_id, "split": split, "seed": seed,
        "per_source": per_source, "sampling_version": 1,
        "eligible_games": eligible_count, "source_counts": dict(Counter(item["source"] for item in assignments)),
        "assignments": assignments,
        "snapshot_sha256": {name: file_hash(snapshot / name) for name in SNAPSHOT_FILES},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "instructions.txt").write_text(
        "Based on the information provided and your preferences, would you consider trying each game?\n"
        "Fill only relevance and notes in ratings.csv, following the displayed order.\n"
        "0 = no, 1 = maybe, 2 = yes. Leave relevance blank if you cannot judge, and explain in notes.\n"
        "Use the name, genres and tags shown. Store links are optional for this pilot; if you open one,\n"
        "record that in notes. Store pages may change or show popularity cues.\n"
        "Record total time spent and any confusing questions separately.\n"
        "Do not inspect manifest.json before rating; it contains recommendation sources and scores.\n",
        encoding="utf-8",
    )
    return manifest


def export_labels(session_dir):
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    snapshot = session_dir / "snapshot"
    for name in SNAPSHOT_FILES:
        if file_hash(snapshot / name) != manifest["snapshot_sha256"][name]:
            raise ValueError(f"Frozen snapshot changed: {name}.")
    catalog = {row["appid"]: row for row in read_csv(snapshot / "games_catalog.csv")}
    expected = {
        item["appid"]: rating_row(catalog[item["appid"]], i)
        for i, item in enumerate(manifest["assignments"], 1)
    }
    ratings = read_csv(session_dir / "ratings.csv")
    ids = [row["appid"] for row in ratings]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Rated candidates must match the frozen sheet exactly, with no missing or duplicate games.")
    labels = []
    for row in ratings:
        for field in RATING_FIELDS[:-2]:
            if row[field] != expected[row["appid"]][field]:
                raise ValueError(f"Rating sheet field changed: {field}. Edit only relevance and notes.")
        value = (row.get("relevance") or "").strip()
        if value not in ("0", "1", "2"):
            raise ValueError("Every candidate needs a rating of 0, 1, or 2. Missing ratings are not negative labels.")
        labels.append({"user_id": manifest["participant_id"], "appid": row["appid"],
                       "relevance": value, "split": manifest["split"]})
    path = session_dir / "labels.csv"
    if path.exists():
        raise ValueError("labels.csv already exists. Keep the completed export unchanged.")
    write_csv(path, labels, ["user_id", "appid", "relevance", "split"])
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create a new participant session.")
    prepare.add_argument("--data-dir", type=Path, default=ROOT / "data")
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--user-id", help="Collected SteamID; prompts if omitted.")
    prepare.add_argument("--participant-id", required=True, help="Alias such as pilot-01.")
    prepare.add_argument("--split", choices=("train", "validation", "test"), default="train")
    prepare.add_argument("--per-source", type=int, default=10)
    prepare.add_argument("--seed", type=int, default=42)
    export = commands.add_parser("export", help="Validate and export a completed rating sheet.")
    export.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            user_id = args.user_id or input("SteamID used during collection: ").strip()
            manifest = prepare_session(args.data_dir, args.output_dir, user_id, args.participant_id,
                                       args.split, args.per_source, args.seed)
            print(f"Prepared {len(manifest['assignments'])} unrated games in {args.output_dir}.")
            print("Give the participant ratings.csv and instructions.txt only.")
        else:
            print(f"Saved completed labels to {export_labels(args.session)}.")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

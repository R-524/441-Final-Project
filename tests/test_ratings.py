import tempfile
import unittest
from collections import Counter
from pathlib import Path

from evaluate import evaluate
from prepare_ratings import export_labels, prepare_session, select_candidates, write_csv
from recommend import read_csv


class RatingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.session = self.root / "session"
        self.games = [{"appid": str(i), "name": f"Game {i}", "genres": "Indie", "tags": "Puzzle"}
                      for i in range(1, 42)]
        self.games[1]["tags"] = self.games[1]["genres"] = ""
        self.games[2]["name"] = ""
        self.history = [{"user_id": "private-user", "appid": "1", "name": "Game 1", "playtime_forever": "60"}]
        self.sellers = [{"appid": str(i), "rank": str(i)} for i in range(1, 42)]
        write_csv(self.data / "games_catalog.csv", self.games)
        write_csv(self.data / "interactions.csv", self.history + [{**self.history[0], "user_id": "another-user"}])
        write_csv(self.data / "top_sellers.csv", self.sellers)

    def prepare(self):
        return prepare_session(self.data, self.session, "private-user", "pilot-01")

    def fill_ratings(self):
        rows = read_csv(self.session / "ratings.csv")
        for i, row in enumerate(rows):
            row["relevance"] = str(i % 3)
        write_csv(self.session / "ratings.csv", rows)
        return rows

    def test_selection_is_unique_unowned_and_has_each_source(self):
        picks, count = select_candidates(self.games, self.history, self.sellers)
        ids = [item["appid"] for item in picks]
        self.assertEqual(count, 38)
        self.assertEqual(len(ids), 30)
        self.assertEqual(len(set(ids)), 30)
        self.assertFalse(set(ids) & {"1", "2", "3"})
        self.assertEqual(Counter(item["source"] for item in picks), {"popularity": 10, "content": 10, "random": 10})

    def test_seed_is_reproducible_independent_of_input_order(self):
        first, _ = select_candidates(self.games, self.history, self.sellers)
        repeated, _ = select_candidates(list(reversed(self.games)), self.history, list(reversed(self.sellers)))
        changed, _ = select_candidates(self.games, self.history, self.sellers, seed=99)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, changed)

    def test_short_source_is_filled_without_duplicate_games(self):
        picks, _ = select_candidates(self.games, self.history, [])
        self.assertEqual(len(picks), 30)
        self.assertEqual(Counter(item["source"] for item in picks), {"content": 10, "random": 10, "random_fill": 10})

    def test_insufficient_pool_does_not_create_a_session(self):
        write_csv(self.data / "games_catalog.csv", self.games[:10])
        with self.assertRaisesRegex(ValueError, "Collect more games"):
            self.prepare()
        self.assertFalse(self.session.exists())

    def test_rating_sheet_hides_scores_and_snapshot_uses_only_an_alias(self):
        self.prepare()
        rows = read_csv(self.session / "ratings.csv")
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(row["relevance"] == "" for row in rows))
        self.assertFalse({"source", "content_score", "popularity_score", "user_id"} & rows[0].keys())
        self.assertEqual([row["order"] for row in rows], [str(i) for i in range(1, 31)])
        for path in self.session.rglob("*"):
            if path.is_file():
                text = path.read_text(encoding="utf-8-sig")
                self.assertNotIn("private-user", text)
                self.assertNotIn("another-user", text)
        self.assertEqual(read_csv(self.session / "snapshot/interactions.csv")[0]["user_id"], "pilot-01")

    def test_existing_session_is_not_overwritten(self):
        self.prepare()
        self.fill_ratings()
        before = (self.session / "ratings.csv").read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(before, (self.session / "ratings.csv").read_bytes())

    def test_export_rejects_blank_and_invalid_ratings(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "Every candidate"):
            export_labels(self.session)
        rows = self.fill_ratings()
        rows[0]["relevance"] = "3"
        write_csv(self.session / "ratings.csv", rows)
        with self.assertRaisesRegex(ValueError, "Every candidate"):
            export_labels(self.session)
        self.assertFalse((self.session / "labels.csv").exists())

    def test_export_rejects_changed_or_duplicate_candidates(self):
        self.prepare()
        rows = self.fill_ratings()
        for changed in (rows[:-1], rows + [rows[0]], [{**rows[0], "appid": "999"}, *rows[1:]]):
            with self.subTest(count=len(changed)):
                write_csv(self.session / "ratings.csv", changed)
                with self.assertRaisesRegex(ValueError, "match the frozen sheet"):
                    export_labels(self.session)

    def test_export_rejects_changed_card_and_snapshot(self):
        self.prepare()
        rows = self.fill_ratings()
        rows[0]["name"] = "Changed card"
        write_csv(self.session / "ratings.csv", rows)
        with self.assertRaisesRegex(ValueError, "field changed"):
            export_labels(self.session)
        path = self.session / "snapshot/games_catalog.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            export_labels(self.session)

    def test_completed_export_evaluates_against_frozen_data(self):
        self.prepare()
        self.fill_ratings()
        path = export_labels(self.session)
        labels = read_csv(path)
        frozen = self.session / "snapshot"
        result = evaluate(read_csv(frozen / "games_catalog.csv"), read_csv(frozen / "interactions.csv"),
                          read_csv(frozen / "top_sellers.csv"), labels, split="train")
        self.assertEqual(result["users"], 1)
        self.assertEqual(result["judgments"], 30)
        self.assertEqual(result["split"], "train")
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_labels(self.session)


if __name__ == "__main__":
    unittest.main()

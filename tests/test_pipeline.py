import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collect_steam_top_sellers as sellers
import enrich_game_tags as enrichment
import recommend
from collect_game_catalog import add_owned_games
from collect_steam_data import save_interactions
from audit_data import audit
from evaluate import evaluate, ranking_metrics


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.catalog = self.root / "games_catalog.csv"

    def test_top_sellers_creates_catalog_and_preserves_new_tags(self):
        games = [{"appid": "10", "rank": "1", "name": "A", "tags": "Puzzle", "genres": "Indie"}]
        with patch.object(sellers, "CATALOG", self.catalog):
            sellers.reorder_catalog(games)
            games.append({"appid": "20", "rank": "2", "name": "B", "tags": "RPG", "genres": "Adventure"})
            sellers.reorder_catalog(games)
            sellers.reorder_catalog(games)
        rows = recommend.read_csv(self.catalog)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["tags"], "RPG")
        self.assertEqual(rows[1]["genres"], "Adventure")

    def test_library_refresh_replaces_user_and_keeps_other_users(self):
        path = self.root / "interactions.csv"
        save_interactions("other", [{"appid": 5, "playtime_forever": 10}], path)
        save_interactions("user", [{"appid": 1}, {"appid": 2}], path)
        save_interactions("user", [{"appid": 2, "playtime_forever": 120}], path)
        save_interactions("user", [{"appid": 2, "playtime_forever": 120}], path)
        rows = recommend.read_csv(path)
        self.assertEqual({(r["user_id"], r["appid"]) for r in rows}, {("other", "5"), ("user", "2")})
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["playtime_forever"], "120")
        self.assertTrue(rows[1]["snapshot_utc"])

    def test_add_history_metadata_keeps_catalog_labels(self):
        write_csv(self.catalog, ["appid", "name", "tags"], [{"appid": "1", "name": "A", "tags": "Puzzle"}])
        history = self.root / "history.csv"
        write_csv(history, ["appid", "name"], [{"appid": "1", "name": "A"}, {"appid": "2", "name": "B"}])
        self.assertEqual(add_owned_games(self.catalog, history), 1)
        self.assertEqual(add_owned_games(self.catalog, history), 0)
        self.assertEqual(recommend.read_csv(self.catalog)[0]["tags"], "Puzzle")

    def test_enrichment_survives_reordering_and_adds_output_columns(self):
        write_csv(self.catalog, ["appid", "name"], [{"appid": "1", "name": "A"}])
        details = {"tags": {"Puzzle": 10}, "genre": "Indie"}
        with patch.object(enrichment, "CATALOG", self.catalog), patch.object(enrichment.time, "sleep"), patch.object(enrichment, "fetch_details", return_value=details) as fetch:
            with patch("sys.argv", ["enrich_game_tags.py", "--limit", "1"]):
                enrichment.main()
            rows = recommend.read_csv(self.catalog)
            self.assertEqual(rows[0]["tags"], "Puzzle")
            self.assertEqual(rows[0]["genres"], "Indie")
            self.assertTrue(rows[0]["steamspy_checked_utc"])
            write_csv(self.catalog, list(rows[0]), [{"appid": "2", "name": "B"}, *rows])
            fetch.reset_mock()
            with patch("sys.argv", ["enrich_game_tags.py", "--limit", "1"]):
                enrichment.main()
            fetch.assert_called_once_with("2")

    def test_enrichment_saves_completed_rows_when_next_request_fails(self):
        write_csv(self.catalog, ["appid", "name"], [{"appid": "1", "name": "A"}, {"appid": "2", "name": "B"}])
        with patch.object(enrichment, "CATALOG", self.catalog), patch.object(enrichment.time, "sleep"), patch.object(enrichment, "fetch_details", side_effect=[{"tags": {"Puzzle": 1}}, RuntimeError("unavailable")]):
            with patch("sys.argv", ["enrich_game_tags.py"]):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    enrichment.main()
        rows = recommend.read_csv(self.catalog)
        self.assertEqual(rows[0]["tags"], "Puzzle")
        self.assertTrue(rows[0]["steamspy_checked_utc"])
        self.assertFalse(rows[1]["steamspy_checked_utc"])

    def test_audit_counts_duplicates_and_missing_history_features(self):
        games = [{"appid": "1", "tags": "Puzzle"}]
        history = [{"user_id": "u", "appid": "1", "playtime_forever": "60"}]
        history += [dict(history[0]), {"user_id": "u", "appid": "2", "playtime_forever": "120"}]
        report = audit(games, history)
        self.assertEqual(report["duplicate_interactions"], 1)
        self.assertEqual(report["played_pair_metadata_coverage"], 0.5)

    def test_recommendation_keeps_score_order_and_excludes_owned(self):
        games = [
            {"appid": "1", "tags": "Puzzle|Indie"},
            {"appid": "2", "tags": "Puzzle"},
            {"appid": "3", "tags": "Puzzle|Indie"},
        ]
        interactions = [{"user_id": "u", "appid": "1", "playtime_forever": "60"}]
        chart = [{"appid": "2", "rank": "1"}, {"appid": "3", "rank": "2"}]
        write_csv(self.catalog, ["appid", "tags"], games)
        history = self.root / "interactions.csv"
        write_csv(history, list(interactions[0]), interactions)
        top = self.root / "top_sellers.csv"
        write_csv(top, ["appid", "rank"], chart)
        with patch.object(recommend, "CATALOG_FILE", self.catalog), patch.object(recommend, "INTERACTIONS_FILE", history), patch.object(recommend, "TOP_SELLERS_FILE", top):
            self.assertEqual([g["appid"] for g, _ in recommend.recommend("u")], ["3", "2"])
            self.assertEqual([g["appid"] for g, _ in recommend.recommend("u", method="popularity")], ["2", "3"])
        self.assertEqual(recommend.score_games(interactions, games), recommend.score_games(interactions * 2, games))

    def test_zero_playtime_and_missing_tags_do_not_create_a_profile(self):
        with self.assertRaisesRegex(ValueError, "No usable metadata"):
            recommend.score_games([{"appid": "1", "playtime_forever": "0"}], [{"appid": "1", "tags": "Puzzle"}])
        self.assertEqual(recommend.game_features({"tags": "其他", "genres": "{}"}), [])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.games = [{"appid": "1", "tags": "Puzzle"}, {"appid": "2", "tags": "Puzzle"}, {"appid": "3", "tags": "Action"}]
        self.history = [{"user_id": "u", "appid": "1", "playtime_forever": "60"}]
        self.chart = [{"appid": "3", "rank": "1"}, {"appid": "2", "rank": "2"}]
        self.labels = [{"user_id": "u", "appid": "2", "relevance": "2", "split": "test"}, {"user_id": "u", "appid": "3", "relevance": "0", "split": "test"}]

    def test_metrics_match_hand_calculation(self):
        metrics = ranking_metrics([0, 2, 1], 2)
        self.assertAlmostEqual(metrics["ndcg@2"], (3 / math.log2(3)) / (3 + 1 / math.log2(3)))
        self.assertEqual(metrics["precision@2"], 0.5)
        self.assertEqual(ranking_metrics([0, 0], 2)["ndcg@2"], 0)

    def test_same_judged_pool_includes_zero_score_candidates(self):
        result = evaluate(self.games, self.history, self.chart, self.labels, k=2)
        self.assertEqual(result["judgments"], 2)
        self.assertEqual(result["methods"]["content"]["precision@2"], 0.5)
        self.assertEqual(result["methods"]["content"]["ndcg@2"], 1)
        self.assertLess(result["methods"]["popularity"]["ndcg@2"], 1)

    def test_rejects_owned_candidates(self):
        self.labels[0]["appid"] = "1"
        with self.assertRaisesRegex(ValueError, "unowned"):
            evaluate(self.games, self.history, self.chart, self.labels, k=2)

    def test_rejects_duplicate_labels(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate(self.games, self.history, self.chart, self.labels * 2, k=2)

    def test_rejects_user_leakage_across_splits(self):
        self.labels[0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "multiple label splits"):
            evaluate(self.games, self.history, self.chart, self.labels, k=2)

    def test_rejects_missing_metadata_and_too_few_judgments(self):
        with self.assertRaisesRegex(ValueError, "at least k"):
            evaluate(self.games, self.history, self.chart, self.labels, k=5)
        self.labels[0]["appid"] = "missing"
        with self.assertRaisesRegex(ValueError, "missing from the catalog"):
            evaluate(self.games, self.history, self.chart, self.labels, k=2)


if __name__ == "__main__":
    unittest.main()

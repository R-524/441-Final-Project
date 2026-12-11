# Where did popularity and the forest succeed?

We analyzed the saved rankings from commit `6471c76`. Each user contributed one later positive review. The task was to retrieve that game from 28 or 29 candidates using earlier reviews. Hit@5 records whether the target appeared in the first five positions. NDCG@5 also rewards placing it nearer the top. Other candidates had unknown relevance.

Popularity found 25 of the 100 targets and the random forest found 20. Only seven hits were shared. The forest found 13 targets popularity missed, while popularity found 18 the forest missed. Both missed the remaining 62. These 62 misses account for every tie in their per-user NDCG@5. Across all users, the forest scored higher for 16 and popularity scored higher for 22.

![Counts of shared and exclusive top-five hits](../results/review_ranking/top5_overlap.png)

Two individual cases illustrate that difference. For one user whose target was Team Fortress 2 (AppID 440), the forest ranked the game first and popularity missed the top five. For one holdout user whose target was Warframe (AppID 230410), popularity ranked it first and the forest missed the top five. These cases were selected to illustrate opposite outcomes. The saved ranks alone cannot explain which feature produced either result.

Mean NDCG@5 was 0.179 for popularity and 0.131 for the forest. The paired difference (forest minus popularity) was −0.047, with a user-bootstrap 95% interval of [−0.131, 0.037]. The sample supports a higher observed mean for popularity but leaves the direction of the population difference uncertain. In the 15-user holdout subset, popularity retrieved three targets and the forest retrieved none. Those users are included in the full 100. The other 85 had been examined earlier.

Interpretation depends on the catalog and the dates. The catalog was drawn from top sellers, and the December 9 popularity snapshot postdates most target reviews. Short review histories also limit the evidence available for personalization. This experiment measures retrieval of a known positive review within that catalog. It cannot establish whether a player would try an unfamiliar title.

## Reproduction

Run `python3 analyze_review_outcomes.py` from the repository root. It reads Peiyang's saved per-user evaluation and writes the [method summary](../results/review_ranking/metric_summary.csv) and overlap figure without retraining. The paired interval comes from the [original run](../results/review_ranking/results.json). Recompute the analysis if the model configuration or candidate pool changes.

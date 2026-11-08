These are invented games, one invented user, and hand-written ratings for an
offline smoke test. They are not collected Steam data or evidence of model quality.

From the repository root:

```sh
python evaluate.py --data-dir examples/demo --labels examples/demo/labels.csv
```

Content ranks the two puzzle candidates first. Popularity ranks the racing
candidate first. This makes it easy to check the reported ranking metrics.

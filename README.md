# veccache-sqlite

Text-to-vector responses cached in SQLite. Keys are sha256 digests of the
normalized text plus the model name, so a rerun only pays for strings the
cache has not seen.

    python -m veccache --db cache.db put "dns a record" --vector "[0.1, 0.2, 0.3]"
    python -m veccache --db cache.db get "DNS A Record"

`get` prints the vector as csv and exits 1 on a miss. `stats` dumps a small
json summary; `purge --older-than 30` drops stale rows. Tests:
`python -m unittest discover -s tests -t .`

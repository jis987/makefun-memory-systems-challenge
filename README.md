# Memory Systems Challenge entry

Entry for the make.fun bounty "Memory Systems Challenge: Beat the Baselines
on memeval" (`u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7`).

`main.py` (Python 3.13, standard library only) reads one case from
`/input/<id>.in` and writes ranked evidence ids to `/output/<id>.out`.

## Approach

1. **Eligibility filter** (the brief's gold rule): only the asking user's own
   events, not superseded/archived/resolved, not open questions, not pinned,
   scope not `user:universal`, and scope sharing a domain with the query.
2. **Weighted BM25** over content + canonical name + aliases (name/alias
   tokens weighted x3), with a whole-alias phrase bonus.
3. **Typo/abbreviation tolerance**: prefix matching (e.g. `mongod` -> `mongodb`)
   and trigram-fuzzy matching (e.g. `eror` -> `error`, `Reedis` -> `Redis`,
   `Mongoose` -> alias `moongoose`), with matches against a name/alias
   counting as a strong signal.
4. **Empty-result rule**: if the best event is not a strong match it must
   score >= 3.0, a strong match >= 2.0, otherwise the answer is `[]`
   (memeval's `empty_result_correct`).

Deterministic: no clock, no randomness, no environment input; identical
outputs across runs and hash seeds.

## Measured results (kit's public dev suite, 77 cases, house pack checker)

- **73/77 cases passed, 96/100 points** (house baselines on the hidden suite:
  `null` 27, `recent` 25, `bm25` 65)
- Worst case 0.06 s per case (cap 0.9 s)

The 4 dev misses: a typo whose only bridge is a weak fuzzy match
(`typsecript`), a query whose decisive qualifier has no recorded belief
(repository-layer error handling), a lexical trap (MongoDB collection
typing), and a semantic case needing world knowledge (Lisbon is a city).

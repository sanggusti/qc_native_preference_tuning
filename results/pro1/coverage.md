# pro1 coverage

Solved vs excluded items per language (n = 1319 each), by group.

| language | solved | screen | parallel | chain |
|---|---|---|---|---|
| en | 239 | 731 | 0 | 349 |
| id | 235 | 731 | 11 | 342 |
| jv | 237 | 731 | 7 | 344 |
| su | 237 | 731 | 5 | 346 |
| min | 236 | 731 | 8 | 344 |
| ace | 233 | 731 | 10 | 345 |
| ban | 235 | 731 | 13 | 340 |
| bjn | 235 | 731 | 9 | 344 |
| bug | 238 | 731 | 9 | 341 |

Full reason breakdown.

| language | solved | number_words | operator_words | percent_coincidence | repetition_encoding | digits_not_parallel | no_annotation | old_chain_broken | chain_target_mismatch | ambiguous | degenerate | sign_flip | no_change | collision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 239 | 511 | 190 | 9 | 21 | 0 | 7 | 1 | 33 | 255 | 3 | 50 | 0 | 0 |
| id | 235 | 511 | 190 | 9 | 21 | 11 | 7 | 1 | 33 | 248 | 3 | 50 | 0 | 0 |
| jv | 237 | 511 | 190 | 9 | 21 | 7 | 7 | 1 | 33 | 251 | 2 | 50 | 0 | 0 |
| su | 237 | 511 | 190 | 9 | 21 | 5 | 7 | 1 | 33 | 252 | 3 | 50 | 0 | 0 |
| min | 236 | 511 | 190 | 9 | 21 | 8 | 7 | 1 | 33 | 251 | 2 | 50 | 0 | 0 |
| ace | 233 | 511 | 190 | 9 | 21 | 10 | 7 | 1 | 33 | 252 | 3 | 49 | 0 | 0 |
| ban | 235 | 511 | 190 | 9 | 21 | 13 | 7 | 1 | 32 | 248 | 3 | 49 | 0 | 0 |
| bjn | 235 | 511 | 190 | 9 | 21 | 9 | 7 | 1 | 33 | 250 | 3 | 50 | 0 | 0 |
| bug | 238 | 511 | 190 | 9 | 21 | 9 | 7 | 1 | 32 | 250 | 2 | 49 | 0 | 0 |

Solved-set alignment across the 9 languages: intersection 226, union 239, min pairwise Jaccard 0.967.
Paired MDE at n = 233 (methodology 10.5): q=0.15: 7.1 pts, q=0.2: 8.2 pts, q=0.3: 10.0 pts.

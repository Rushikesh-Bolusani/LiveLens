# Early stopping: decide before the end

Early stopping for video and audio checks: decide as soon as the running mean is clearly AI or clearly human. Rule (livelens.settle): after at least kmin scores, stop when the mean is >= hi or <= lo; at kmax, decide anyway. lo / hi / kmin are chosen on dev only (fewest scores needed, without more errors than watching/listening to it all); test is scored once with the chosen rule.

| Mode | Set | n streams | rule (lo, hi, kmin) | error, all scores | error, early stop | scores used (mean) | decided early |
|---|---|---|---|---|---|---|---|
| video | dev (chosen here) | 1647 | (0.35, 0.7, 3) | 1.0% | 1.0% | 2.94 of 3.66 frames | 72% |
| video | **GenVideo held-out** (test, once) | 2849 | (0.35, 0.7, 3) | 1.1% | 1.1% | 2.93 of 3.60 frames | 67% |
| video | **GenBuster modern generators vs held-out real** (test, once) | 1330 | (0.35, 0.7, 3) | 3.6% | 3.6% | 3.03 of 4.00 frames | 97% |
| audio | dev (chosen here) | 33 | (0.15, 0.6, 1) | 3.0% | 3.0% | 1.00 of 3.94 4 s windows | 94% |
| audio | **fresh speaker recordings (TEST 2)** (test, once) | 34 | (0.15, 0.6, 1) | 2.9% | 2.9% | 1.03 of 3.65 4 s windows | 85% |

Chosen rules (copied into livelens.EARLY): {"video": [0.35, 0.7, 3], "audio": [0.15, 0.6, 1]}

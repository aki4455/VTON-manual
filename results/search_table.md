| Language | Method | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|
| uz (n=33) | BM25 (keywords) | 0.03 | 0.03 [0.00-0.09] | 0.051 |
| uz (n=33) | Multilingual E5 (meaning) | 0.15 | 0.27 [0.12-0.42] | 0.219 |
| uz (n=33) | Hybrid RRF (k=20) | 0.12 | 0.24 [0.12-0.39] | 0.195 |
| ru (n=33) | BM25 (keywords) | 0.00 | 0.00 [0.00-0.00] | 0.009 |
| ru (n=33) | Multilingual E5 (meaning) | 0.15 | 0.39 [0.24-0.58] | 0.266 |
| ru (n=33) | Hybrid RRF (k=20) | 0.12 | 0.39 [0.24-0.58] | 0.251 |
| en (n=33) | BM25 (keywords) | 0.82 | 0.97 [0.91-1.00] | 0.879 |
| en (n=33) | Multilingual E5 (meaning) | 0.58 | 0.79 [0.64-0.91] | 0.674 |
| en (n=33) | Hybrid RRF (k=20) | 0.64 | 0.94 [0.85-1.00] | 0.780 |
| all (n=99) | BM25 (keywords) | 0.28 | 0.33 [0.24-0.42] | 0.313 |
| all (n=99) | Multilingual E5 (meaning) | 0.29 | 0.48 [0.38-0.59] | 0.386 |
| all (n=99) | Hybrid RRF (k=20) | 0.29 | 0.53 [0.42-0.63] | 0.409 |

CPU latency per query (ms, 4 threads): bm25 median 0.0 / p95 0.0, dense median 12.7 / p95 14.1, hybrid median 12.9 / p95 14.2

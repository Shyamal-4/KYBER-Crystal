_CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (2 cores) | GPU: none detected | ML-KEM-768 | Python 3.13.18_

| Implementation | KeyGen/s | Encaps/s | Decaps/s | Encaps vs Python |
|---|--:|--:|--:|--:|
| Python (kyber.py, 1 core) | 162 | 118 | 83 | 1x |
| C++ CPU, 1 thread | 9,545 | 13,718 | 10,657 | 117x |
| C++ CPU, 2 threads | 9,643 | 21,193 | 18,240 | 180x |

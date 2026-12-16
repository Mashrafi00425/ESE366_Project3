# Project 3: local and analytical evaluation
The Jetson lab was unavailable. This package contains the original CUDA implementation, the prepared Project 3 hardware runner, genuine November Project 2 Orin records, new x86 CPU measurements and an explicitly illustrative analytical search. No Project 3 Jetson measurements or new CIFAR-10 classification accuracy are claimed. Review the report and source, and disclose AI assistance in accordance with course policy.

## Reproduce local experiments
From this directory (GCC with _Float16 support, OpenMP, Python 3):
```
make cpu-check
python3 -m unittest discover -s tests -v
g++ -O3 -std=c++17 -fopenmp src/local_bench.cpp -o /tmp/ese366_local_bench
/tmp/ese366_local_bench > results/local/cpu_synthetic.csv
python3 local_model.py
python3 report_offline.py --output ESE366_Project3_Report_Local_and_Model.pdf
```
Report generation needs ReportLab. Timings vary by CPU, host workload and compiler. The local CPU synthetic input set is not CIFAR-10 and has no ground-truth labels. Offline scenario CSVs contain model outputs, not hardware measurements. The model uses historical square GEMM throughput as a proxy, reference architecture capacities, and explicit assumed transfer/elementwise costs; it is not a validated device predictor. The native lab commands in README.md remain unexecuted for Project 3.

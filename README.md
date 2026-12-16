# ESE 366 — Project 3: Hardware/software partitioning of the CUDA FNN
Mashrafi Rodan | Prof. Alex Doboli | Fall 2026 | December 15, 2026

**Status:** implementation prepared, CPU checkpoint and optimizer unit tests passed. Native CUDA compilation, correctness, timings, and CIFAR-10 accuracy for this project have not been verified yet. The included historical results are actual Project 2 records, not Project 3 measurements.

## Lab instructions (Jetson Orin Nano)

1. Unzip the archive on the Jetson (or transfer it over SSH as in Project 2) and `cd ESE366_Project3`.
2. If the CIFAR-10 binary dataset is already on the Jetson, reuse it, e.g.:

```bash
export CIFAR_DIR=/absolute/path/to/cifar-10-batches-bin
```

The path must contain `test_batch.bin` and `data_batch_5.bin`. Otherwise leave CIFAR_DIR unset; the runner downloads and checks the official archive. No retraining is necessary: three original trained models are included.

3. Compile and run the small verification:

```bash
bash run_lab.sh --smoke
```

If the smoke test fails, save the terminal output. Do not proceed with failed checks. The Makefile defaults to `sm_87` (Orin Nano), with a C++17 CUDA compiler and OpenMP. On another supported GPU set `make ARCH=...` (but comparisons then describe a different machine). The runner requires Python 3 only (no PyTorch, pip, or internet after data is ready).

4. Run the nine shape/precision/sensitivity experiment groups and full primary-model accuracy check:

```bash
bash run_lab.sh --full-eval
```

Default per-shape evaluation is the first 512 test images and 256 validation images from the withheld half of training batch 5, with all methods within a shape using exactly the same records. `--full-eval` also checks the primary H=128 B=16 model on all 10,000 test images. The full sweep launches many processes and may take substantial lab time; all completed rows are saved progressively. For a smaller first pass use `bash run_lab.sh --shapes 128x16 --full-eval` or `bash run_lab.sh --quick` (H=128, B=1 and 64 only). A subset is **not** all required matrix sizes. Use `--count 1024 --validation 512` for a larger common subset. `--full-search` is optional and greatly expands the measured configuration pool.

5. Return the measurements:

```bash
zip -r ESE366_Project3_Lab_Results.zip results
```

Include `lab_environment.txt` and `lab_run.log`; do not overwrite original P2 logs. If ReportLab is installed, `python3 report.py --results results/jetson --output ESE366_Project3_Report.pdf` adds result tables. Review the measured results, limitations and any rejected configurations before printing/submitting. If ReportLab is not available, no installation is required just to run the experiments: take the results ZIP back and generate the report elsewhere.

## What is implemented

- Inference process graph: host input -> GEMM1 -> bias/ReLU -> GEMM2 -> bias -> softmax -> host probabilities. A five-bit mask assigns each compute node to CPU or GPU independently (bit 0 is GEMM1). The training graph is described for context, but backpropagation is not repartitioned; the existing trained model is reused to isolate real-time inference acceleration.
- Baselines: row-major OpenMP CPU FP32; original Project 2 tiled GEMM/bias/ReLU kernels plus the original softmax variant, with the same model/input/output boundary. Separate `old` mode uses the actual Project 2 resident GPU-only logits benchmark. Old timing cannot be compared directly to new end-to-end latency. `resident` measures the selected all-GPU implementation through logits with no host transfer; hybrid mappings have no directly equivalent resident-only measurement.
- Profile each graph stage in both domains and boundary edges in both directions. Query compiled register usage, shared allocation, grid size, occupancy and device L2. Estimate active-lane efficiency, memory traffic, synchronization and cache pressure. Jetson's GPU is integrated and shares DRAM with the CPU, so H2D/D2H is measured using CUDA copies; there is no discrete-GPU PCIe transfer on this path.
- Simulated annealing (2,400 iterations per search; single-node and adjacent-node flips, launch-config changes, one/two independent batch workers). Cost adapts all three terms in Eles et al. section 3.3, plus measured latency/throughput and validation accuracy. Exhaustive enumeration audits the annealing result without selecting it. The default search is a measured discrete subset, not all conceivable CUDA configurations.
- Numerical modes: FP32 or FP16 rounded GEMM operands with FP32 accumulation, FP32 biases and softmax; optional CUDA `__expf` vs `expf`. CPU also uses rounded operands when selected. No Tensor Core acceleration claimed. Search estimates validation accuracy per precision/fast-exp mode on the same withheld set, then validates the actual chosen mapping. Strict and relaxed allowed validation losses are 0.5 and 2 percentage points relative to same-model CPU FP32. Infeasible options are recorded, not hidden.
- Matrix shapes: hidden widths 64, 128, 256, batch sizes 1, 16, 64. The 64/256 checkpoints were trained on a smaller training set than H=128 in Project 2, so cross-width accuracy is confounded; precision comparisons within one checkpoint are controlled.
- Sensitivity: actual tile size (nearest feasible threads/block), elementwise block size (rounded to warp), grid scaling +/-25%, plus re-optimization with modeled +/-25% register/shared-memory budgets, L1/L2 capacity, data volume and synchronization intensity. The physical SM/cache/register capacities cannot be altered by software; modeled perturbations select a new mapping that is then actually run on the unchanged Jetson. The report must not describe this as physical hardware modification. Launch changes are not always exactly +/-25% because of integer grid rounding, supported tile shapes and hardware limits. A varied CUDA setting has no runtime effect on a CPU-only mapping or a stage assigned to CPU; report this if observed.
- Parallelism: two separate engines/streams process alternating batches; both workers are timed over one wall-clock interval after warm-up. This evaluates potential CPU/GPU overlap across batches, not within the serial forward dependency chain. Pageable buffers and shared DRAM may limit overlap. CPU OpenMP defaults to 3 threads per worker.

## Result files
- `benchmarks.csv`: all measured test runs, latency ms/batch, throughput images/s, accuracy fraction, cross entropy, configuration and CPU/GPU mapping.
- `weights.csv`: measured node/edge values and architecture proxies for each shape and candidate; `choices.csv`: annealing results and exact audit; `annealing.csv`: search traces; `sensitivity.csv`: measured perturbation runs; `resident.csv`: separate GPU-resident forward timing; `checks.csv`: numerical error checks; `rejected.csv` if applicable; `device.json`: actual CUDA properties.
- `baseline/`: unchanged original source and historical P2 records. `models/`: checkpoints copied unchanged from P2 final submission (H=128 from large_45000; H=64/256 from sweep_hidden directories).

## Local checks (without a CUDA device)

```bash
make cpu-check
python3 -m unittest discover -s tests -v
```

`tests/test_optimizer.py` uses a deliberately artificial profile only to test algorithm mechanics; fixture values are never inserted into experimental output. GPU smoke checks must still pass on hardware. No new GPU performance or accuracy has been claimed.

## References
1. P. Eles, Z. Peng, K. Kuchcinski, A. Doboli, “System Level Hardware/Software Partitioning Based on Simulated Annealing and Tabu Search,” Design Automation for Embedded Systems, 2, pp. 5–32, 1997. Author publication page: https://www.ida.liu.se/labs/eslab/publications/PAP.shtml?ARTICLEDB=../publications/pap/PAP.txt&EMAILDB=../publications/pap/EMAIL.lst&EXTRADIR=../publications/pap/db&exact=Kluwer-DAES ; full text: https://www.researchgate.net/publication/2248298_System_Level_HardwareSoftware_Partitioning_Based_on_Simulated_Annealing_and_Tabu_Search .
2. NVIDIA CUDA Programming Guide (CC 8.7 unified L1/shared memory), https://docs.nvidia.com/cuda/archive/12.3.0/cuda-c-programming-guide/ ; CUDA for Tegra, https://docs.nvidia.com/cuda/archive/12.6.3/cuda-for-tegra-appnote/index.html .
3. A. Krizhevsky et al., CIFAR-10, https://www.cs.toronto.edu/~kriz/cifar.html .
4. Mashrafi Rodan, ESE 366 Project 2 final report and source, November 2026; ESE 327 & 566 Project 3 assignment sheet, Fall 2026 (used for ESE 366 as supplied).

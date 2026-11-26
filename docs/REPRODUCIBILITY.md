# Reproducibility report

## What was reproduced

On 26 November 2026, the public ColPali v1.3 Transformers checkpoint encoded 400 real page images and 320 real source queries from four ViDoRe test splits. Each active page sequence contained 1,024 image-token positions and six non-image tokens. The observed non-image IDs were 2, 50721, 573, 2416, 235265 and 108. The adapter used the processor's image-token mask and attention mask and cast model output to FP16 for storage. The full extraction, including model initialization, took 362.03 s. The checkpoint commit was `133a9eb02947310513f52f8f0d39d622e0eab8dc`.

The independent sample has 100 pages and 80 queries per source. Row order and a threshold of at least 508 eligible content patches determined membership. There is no train/test adaptation. The original experiment's exact membership is unknown. Match the four dataset commits and the recorded IDs to rebuild this run. [Selection manifest](../results/study/sample.csv) · [Dataset revisions](../configs/vidore_revisions.json) · [Commands](QUICKSTART.md)

### Published reference and independent measurements

| At B=128 | Final paper | This public-data sample |
|---|---:|---:|
| Full ColPali macro nDCG@5 | 85.65% | 81.56% |
| LayoutBudget-Pro macro nDCG@5 | 84.91% | 75.45% |
| LayoutBudget-Pro Recall@1 | 70.94% | 67.50% |
| Quality retention | 99.14% | 92.51% |
| Vector-record storage | 15.71 KiB/page | 15.8241 KiB/page |
| Full serialized index | Unspecified beyond vector headers | 21.0489 KiB/page |
| Compression against raw FP16 | 16.4× | 16.27× for records, 12.23× for the index |
| Compressed / full exhaustive latency | 0.38 / 2.41 ms/query | 7.21 / 68.88 ms/query |
| CPU visual analysis | <3.8 ms/page | 11.18 ms/page mean, 10.87 median |

The paper calls a 1024-byte unit KB. All values above use KiB. Local float32 search produced a 9.55× latency improvement. Timings exclude query encoding, dequantization at load and initial I/O. Reading, decoding and resizing the original images for analysis took a separate 54.60 ms/page on average. Timing depends on the machine, workload and libraries. [Measurements](../results/study/benchmark/metrics.csv) · [Page-level timers](../results/study/benchmark/analysis_time.csv)

**Storage discrepancy.** The independent index averaged 10.815 INT4 vectors/page. At 128 vectors/page that produced 15,691.84 payload bytes plus 512 header bytes. The paper's 15.71 KiB implies about 12.64 INT4 vectors/page under its accounting convention. The 0.114 KiB difference in vector records follows directly from the precision mix. Recording region boxes, patch membership and other provenance added 5,233.38 bytes/page on average, and the archive added a further 117 bytes/page. These two overheads explain the difference between 15.82 and 21.05 KiB. Independent reruns can differ slightly in compressed JSON length when floating-point diagnostics change in the last digits.

**Quality discrepancy.** The full, uncompressed baseline already differed from the paper by 4.09 macro nDCG points. The compressed system trailed its own full baseline by 6.11 points (paired 95% interval −8.49 to −3.89). This establishes a gap on the local sample. The unavailable original split prevents attributing that gap to one implementation choice. Candidate set composition, source mix, checkpoint, capacity filter and classifier rules all differ or remain unknown. At B=128 the local domain scores were 88.23% Text-Heavy, 70.00% Table-Heavy, 85.24% Figure-Heavy and 58.32% Mixed-Practical. [Domain scores](../results/study/benchmark/domains.csv) · [Paired bootstrap](../results/study/benchmark/bootstrap.csv)

**Ablations.** Keeping total B fixed, using linear area scaling raised macro nDCG@5 to 77.72%. Removing visual importance gave 77.08%, removing registers 75.81%, removing consolidation 76.18%, removing mixed precision 75.89%, and removing the diversity penalty 74.76%. The paper's large no-register collapse did not recur. Its historical no-register node also changed pooling and precision. These comparisons used independent switches on identical pages and queries. [Ablation measurements](../results/study/ablations/metrics.csv) · [Paired intervals](../results/study/ablations/bootstrap.csv)

## Actual environment

The study ran on Windows 11 with an Intel64 Family 6 Model 183 CPU and an NVIDIA GeForce RTX 3050 Laptop GPU with 6144 MiB VRAM, driver 581.86. Encoding used CUDA and BF16. Analysis and scoring used CPU. Python 3.14.7, NumPy 2.5.3, PyTorch 2.14.0+cu130, Transformers 5.22.1, OpenCV 5.1.0.95 and SciPy 1.18.1 were used. OPENBLAS_NUM_THREADS was 1. The budget sweep used seed 42 for 5,000 paired resamples. Each run manifest records its configuration, timestamp, elapsed time, versions, Git state, dataset digest and output filenames. The primary run started on code revision `82f857e` and recorded repository HEAD `197f0bb` when it wrote its manifest. Subsequent code records Git state at run start.

- [Budget sweep manifest](../results/study/benchmark/run.json)
- [Ablation manifest](../results/study/ablations/run.json)
- [Official hierarchical-pooling run](../results/study/official_pooling/benchmark/run.json)

## Evidence categories

1. **Paper-reported results** are transcribed in [PAPER_REFERENCE.md](PAPER_REFERENCE.md). No experiment or figure reads those numbers.
2. **Independently verified properties** include canonical token counts, conservation, precision packing, decoded tensor shape, serialized byte counts and exhaustive retrieval.
3. **Local empirical evidence** is the pinned public-data study above. The real-PDF example and smaller public subset also exercised the file workflow.
4. **Controlled data** are used by CPU tests for known answers, malformed inputs and mathematical edge cases. Test values have no role in study metrics.
5. **Unreproduced claims** include the original split metrics, register variance percentage, and significance against the paper's ColParse baseline. The original qrels, scores, selection IDs, timing hardware, runtime versions, encoder revision and LLM decoding details are unavailable.

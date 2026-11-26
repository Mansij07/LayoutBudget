# Experiment protocol

Freeze the encoder, page membership, model revision and query judgments before compression. Each method ranks all indexed pages. The runner validates finite canonical page arrays, recognized evidence type, nonempty unique IDs, query dimensions and qrel references. It records a digest over input bytes, page imagery, query identities and judgments. Record random seed 42. No learned parameters are fitted.

## Compared representations

| Result ID | Implemented configuration and attribution |
|---|---|
| full | Original 1030 FP16 vectors. Official ColPali extraction is shared across methods. |
| mean_single | Paper's single-vector comparator. Average all 1030 rows. MaxSim with one document row gives the summed query-vector dot product. It yields the same ranking as query mean pooling. Official trained BiPali has different weights. |
| norm_topk | Paper's descending-L2 pruning comparator. Stable row-order ties. Official DocPruner uses additional importance machinery and has no comparable outputs in this run. Normalized encoder outputs can make this comparator sensitive to rounding. |
| uniform_windows | Divide the 32×32 visual grid into near-square disjoint spatial windows. Use round(√B) row strips and distribute column counts to total B. Average every window, exclude prompt tokens. |
| hierarchical_ward | Budget-matched implementation of Ward clustering of dot-distance profiles and L2-normalized cluster means, based on the ColPali Engine pooler. Request exactly B clusters. The upstream pool-factor API limits the number via integer division. Numerical ties and dtype can produce different clusters. |
| visual_cosine_pool | Independent training-free semantic clustering comparator inspired by Ma et al. Average-linkage cosine clustering of 1024 visual vectors into B−6 groups, mean per cluster plus six original prompts. The trained Light-ColPali system uses separately tuned weights. |
| layoutbudget | Final-paper profile with weighted density, conditional precision and four registers. |

Upstream methods: [ColPali](https://github.com/illuin-tech/colpali), [hierarchical pooling source](https://github.com/illuin-tech/colpali/blob/main/colpali_engine/compression/token_pooling/hierarchical_token_pooling.py), [DocPruner](https://arxiv.org/abs/2509.23883), [Light-ColPali](https://aclanthology.org/2025.findings-acl.1003/) and [ColParse](https://arxiv.org/abs/2603.01666).

The separate official-pooling run executed `colpali-engine==0.3.18`, `HierarchicalTokenPooler.pool_embeddings` with `pool_factor=8` and `num_workers=1`. For 1,030 input rows this yielded 128 vectors for every page. It scored 79.74% macro nDCG@5 and 72.50% Recall@1 on the same corpus. LayoutBudget-Pro trailed it by 4.29 macro points, paired 95% interval −6.71 to −1.95. [Official run](../results/study/official_pooling/benchmark/metrics.csv) · [Pinned upstream code](https://github.com/illuin-tech/colpali/blob/3520798500f5d0f54b1d0b6b75104d82c51462a5/colpali_engine/compression/token_pooling/hierarchical_token_pooling.py)

ColParse uses parsed subimages, re-encoding and page-level fusion. A region-wise mean of raw patches would implement a different experiment. To compare a compatible external run, add `external: {ColParse: {manifest: ../data/colparse/export.json}}` to the benchmark config. Export JSON requires source, version, configuration, checkpoint, revision and budgets. Each budgets entry maps a string budget to an exact {page ID: FP16 NPY filename} mapping. The runner rejects query-space, budget and page-set mismatches. Variable-budget or independently trained query encoders require a separate protocol.

## Measurements and inference

One warm-up query per resident index precedes timing. Each measured query includes score calculation, finite-query validation, ranking and stable ID tie-breaking. It excludes model inference, file access, page decoding and index construction. Arrays are resident FP32 on CPU. Latency repeats can be configured. Fix OPENBLAS_NUM_THREADS for comparable throughput. Separately time the pixel classifier on decoded 448×448 RGB and record decode/resize time.

Run all eight budgets on one fixed corpus. Full and single-vector baselines have fixed sizes. The ablation runner uses the same total budget with one switch changed at a time. Removing registers reallocates their budget to content. Removing visual importance sets both pixel terms in w to zero, retaining the embedding-norm term. Removing diversity retains importance ranking. Removing consolidation returns anchors. Removing mixed precision stores FP16. Linear density sets γ=1. Historical codification nodes combine several changes.

Report domain nDCG as a query mean within each domain, then average domain means equally. Pair query rows by ID. Within each domain, sample paired differences with replacement at the original domain sample size. Average domain means in each of 5000 replicates. Report a percentile 95% interval and a one-sided null-centered p-value with add-one correction. Minimum attainable p=1/5001. Tests are exploratory, unadjusted for multiple comparisons. A positive point estimate alone does not establish an advantage. Missing original per-query scores prevent repeating the paper's ColParse significance test.

The metrics CSV reports fractions, figures label percentages. Quantization RMSE compares the selected/consolidated FP32 vectors against their decoded form and excludes selection distortion. For FP16 baselines the quantizer metric is inapplicable. The Pareto frontier uses measured total index bytes and macro nDCG across available systems.

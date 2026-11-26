# Data and judgments

The public adapter consumes the pinned test shards listed in [the revision manifest](../configs/vidore_revisions.json). It reads each split in shard/row order, takes the first unique image filenames with nonempty original queries and adequate content capacity, and keeps their supplied image–query associations. Each query has one positive page in this evaluation. Unjudged alternative answers are scored as nonrelevant. Source row IDs, filenames, split revisions and selection settings are retained. All selected pages compete for every query.

The 400-page configuration uses 100 pages per domain and 80 queries from the first 80 accepted pages per domain. The remaining 20 pages supply additional candidates. A minimum of 508 nonblank patches makes B=512 feasible with four registers. This filters out sparse pages and changes the population. Each domain label describes the source profile: the ArXivQA split includes scientific figures. The labels do not constitute page-level layout annotations. Actual within-page features come from pixels. The four upstream test sets are [ArXivQA](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled), [TAT-DQA](https://huggingface.co/datasets/vidore/tatdqa_test), [InfoVQA](https://huggingface.co/datasets/vidore/infovqa_test_subsampled) and [DocVQA](https://huggingface.co/datasets/vidore/docvqa_test_subsampled).

## Bring extracted data

Store manifest.json, images and NPY arrays in a directory. Paths are relative to the containing manifest. One FP16 NPY per page contains a finite [1030,128] matrix. For model outputs in another token order, reorder by processor image token IDs first. Unpadded queries are [M,128]. All vectors must share an encoder revision. The canonical layout declaration is an assertion by the data provider.

```json
{
  "dataset_version": "my-corpus-v1",
  "evidence": "local",
  "layout": "visual1024_prompt6",
  "checkpoint": "vidore/colpali-v1.3-hf",
  "revision": "133a9eb02947310513f52f8f0d39d622e0eab8dc",
  "pages": [{"id":"p1","domain":"Table-Heavy","image":"p1.png","embedding":"p1.npy"}],
  "queries":"queries.json"
}
```

```json
[{"id":"q1","domain":"Table-Heavy","embedding":"q1.npy","qrels":{"p1":1}}]
```

Optional per-page fields include a JSON metadata object and a cell_ids path to an integer NPY [1024]. Give distinct cells distinct IDs within each region. With partial annotations, give each unknown patch a separate ID to avoid merging unknown cells. Use the same page image seen by the encoder, with the same orientation and crop.

For raw input, pass a PDF, a flat folder of PDFs, or a JSON source descriptor to extract_embeddings. A source descriptor contains pages with id/image/domain, dataset_version, evidence, and a queries array with id/text/domain/qrels. Extraction preserves the original pixel image and writes both page and unpadded query arrays. PDF-only extraction writes an empty query list. The real PDF example encodes an arbitrary user query against that index. Adjust expected_counts in the benchmark YAML for a new corpus. Omit it for exploratory subsets. Keep real and controlled-test inputs in separate directories.

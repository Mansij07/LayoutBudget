# Python API

- `layoutbudget.config.Config` stores the budget and algorithm controls. `configured(mapping)` reads nested pixel thresholds.
- `analyze(image, rules)` in analysis.sobel_entropy returns class IDs [32,32], component IDs [32,32], patch entropy/saliency [1024], component boxes and patch IDs. Class ID order is defined by config.LABELS.
- `allocate(capacities, weights, budget)` in allocation.water_filling returns a bounded integer vector. Infeasible input raises ValueError.
- `compress(image, embeddings, config, cell_ids=..., metadata=...)` and `compress_batch(pages, config)` in compression.pipeline accept aligned pixels and canonical FP16 data. Batch input is an iterable of (id,image,array). Each result is a PackedPage.
- `PackedPage.dumps()`, `PackedPage.loads(bytes)`, `.vectors()` and `.storage()` serialize, validate, reconstruct and account for representation bytes. Unsigned per-vector codes carry FP16 affine headers.
- `save_index(path, iterable_of_id_page_pairs)` in indexing.compressed_index writes a complete archive. `load_index(path)` opens its scoring view. `SearchIndex({id:matrix})` in retrieval.maxsim also accepts uncompressed data. `rank(query)` and `rank_batch(queries)` return ordered (id,score) pairs.
- `ColPaliAdapter.pages(images)` yields (canonical array,prompt-token IDs). `queries(texts)` yields unpadded query arrays. The official processor and model share a revision.
- `evaluation.benchmark.run(config_path, ablations=False)` evaluates a manifest. `evaluation.plots.plots(run_directory, output_directory)` reads measured CSV outputs. Configured dataset/output paths resolve relative to the YAML file.

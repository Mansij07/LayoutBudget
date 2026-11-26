# Architecture

A ColPali page has 128-dimensional visual evidence at each spatial position plus six prompt vectors. On uniform pages several neighboring patches can represent the same feature. In tables an adjacent patch can represent a different amount or label. A window mean can therefore remove the very direction that a query token would have matched.

```mermaid
flowchart LR
    I[Page pixels] --> L[Sobel entropy and morphology]
    L --> D[Connected components and density]
    D --> K[Bounded water filling]
    E[Canonical FP16 vectors] --> A[Select and consolidate anchors]
    K --> A
    E --> G[Blank and prompt centroids]
    L --> G
    A --> P[Packed vector records and provenance]
    G --> P
    P --> X[Disk index]
    X --> V[Resident float32 scoring view]
    Q[Query token vectors] --> M[MaxSim ranking]
    V --> M
```

The official model runs only in the extraction command. CPU indexing can run in a separate environment. Input page IDs and retrieval query IDs are independent. Selection uses pixels, page embeddings and optional known cell labels. It never receives relevance judgments or query embeddings.

Patch coordinates are row = id // 32 and column = id % 32. Region boxes use grid coordinates (left, top, right exclusive, bottom exclusive). Content records keep original anchor and contributing patch IDs. Register records identify their source and list the input rows that formed the centroid. The analysis API exposes the full segmentation. Storage files retain the component summaries and output provenance. CPU search unpacks records once on index load. Its resident float32 scoring view occupies more memory than the file.

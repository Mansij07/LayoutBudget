import json

import numpy as np
import pytest
from PIL import Image

from layoutbudget.cli import main
from layoutbudget.io import write


def test_preextracted_flow(tmp_path, capsys):
    im = np.full((448, 448), 255, np.uint8)
    im[::14, :] = im[:, ::14] = 0
    Image.fromarray(im).save(tmp_path / "page.png")
    np.save(tmp_path / "page.npy", np.ones((1030, 128), np.float16))
    np.save(tmp_path / "q.npy", np.ones((2, 128), np.float16))
    write(
        tmp_path / "manifest.json",
        {
            "layout": "visual1024_prompt6",
            "pages": [
                {
                    "id": "one",
                    "image": "page.png",
                    "embedding": "page.npy",
                    "metadata": {"document": "test"},
                }
            ],
        },
    )
    write(tmp_path / "queries.json", [{"id": "q", "embedding": "q.npy"}])
    packed, index = tmp_path / "packed", tmp_path / "index"
    main(["compress", "--input", str(tmp_path), "--output", str(packed)])
    main(["build_index", "--input", str(packed), "--output", str(index)])
    main(["run_retrieval", "--index", str(index), "--queries", str(tmp_path / "queries.json")])
    assert json.loads(capsys.readouterr().out)["ranking"] == [["one", 256]]
    with pytest.raises(SystemExit):
        main(["compress", "--input", str(tmp_path), "--output", str(packed)])


@pytest.mark.parametrize(
    "name",
    [
        "extract_embeddings",
        "compress",
        "build_index",
        "run_retrieval",
        "run_benchmarks",
        "run_ablations",
        "generate_plots",
        "verify_installation",
    ],
)
def test_cli_help(name):
    with pytest.raises(SystemExit) as result:
        main([name, "--help"])
    assert result.value.code == 0

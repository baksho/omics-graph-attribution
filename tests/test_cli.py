import json

import numpy as np
import pandas as pd

from omicsgraph.cli import main


def test_real_command_end_to_end(tmp_path):
    rng = np.random.RandomState(0)
    n, genes = 60, [f"GENE{i}" for i in range(12)]
    samples = [f"S{i}" for i in range(n)]
    y = np.array([0, 1] * (n // 2))
    expr = pd.DataFrame(rng.randn(n, 12), index=samples, columns=genes)
    expr["GENE0"] += 2.0 * y                                  # one genuinely informative gene
    meth = pd.DataFrame(rng.randn(n, 12), index=samples, columns=genes)
    expr.to_csv(tmp_path / "expr.csv"); meth.to_csv(tmp_path / "meth.csv")
    pd.DataFrame({"label": np.where(y == 1, "case", "ctrl")}, index=samples).to_csv(tmp_path / "labels.csv")
    ring = "\n".join(f"GENE{i},GENE{(i + 1) % 12},900" for i in range(12))
    (tmp_path / "edges.csv").write_text("a,b,score\n" + ring + "\n")
    (tmp_path / "p.gmt").write_text("PWA\td\t" + "\t".join(genes[:6]) + "\nPWB\td\t" + "\t".join(genes[6:]) + "\n")
    out = tmp_path / "out"
    main(["real", "--omics", f"expr={tmp_path/'expr.csv'}", f"meth={tmp_path/'meth.csv'}",
          "--labels", str(tmp_path / "labels.csv"), "--edges", str(tmp_path / "edges.csv"),
          "--score-col", "score", "--gmt", str(tmp_path / "p.gmt"), "--min-pathway-genes", "3",
          "--ensembles", "2", "--members", "2", "--top-k", "4", "--out", str(out)])
    gi = pd.read_csv(out / "gene_importance.csv")
    assert len(gi) == 12 and gi["importance"].sum() > 0
    assert gi.iloc[0]["gene"] == "GENE0"                       # the planted informative gene ranks first
    assert (out / "pathway_importance.csv").exists()
    res = json.load(open(out / "real_run.json"))["result"]
    assert len(res["test_auroc_per_ensemble"]) == 2 and "stability_between_ensembles" in res

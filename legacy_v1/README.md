# legacy_v1 — first-submission code, data and results (not used by the revision)

Kept unchanged for traceability. An audit during the revision found that:

* the v1 manuscript's Tables 4-7 do not match `results/tables/comparison.json` produced by this code
  (e.g. here the plain Transformer has the best availability R², and energy RMSE is ~24 W vs 1.31 W in the paper);
* `data/efc_dataset.csv` is not reproduced by `scripts/generate_dataset.py`, and its provenance is undocumented;
* several v1 figures were drawn from hand-typed coordinates in the LaTeX source.

All v1 numerical results are therefore withdrawn. The revision (repository root) rebuilds the dataset from
public traces with a documented emulator and regenerates every table and figure from code.

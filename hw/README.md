# Hardware-results analysis (Section VI)

After the bench day, copy the logs to `hw_logs/<date>/` with a `trials.csv` (format in `analyze_hw.py`), then:

    python hw/analyze_hw.py hw_logs/<date> --out hw/results

It writes `hw/results/hw_table.tex` (rows for Table `tab:hw`), `hw/results/hw_roc.pdf` (Fig. `fig:roc`) and
`hw/results/hw_results.json` (every number). Thresholds default to the firmware's (`collision_nm` 0.08 Nm,
T_coll 40 ms); pass `--coll-thresh` / `--t-coll` if the firmware config changes.

Known gap: the firmware has no pulse test yet, so encoder and phase faults are both reported as ENC/PHASE.

Self-test on synthetic logs with known answers (no hardware data): `python -m pytest -q hw/test_analyze_hw.py`.

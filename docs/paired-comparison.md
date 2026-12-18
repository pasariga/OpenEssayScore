# Compare two scoring systems on the same held-out essays

**No model artifacts, essays or API calls needed.** This local command is for
researchers who can export two sets of already frozen predictions for the same
independently held-out group. The report is descriptive, not a calibration
procedure, a grading rule, or grounds to deploy either model.

After installing the package, try:

```bash
python -m openessayscore compare-demo --format markdown
```

Forty artificial rows demonstrate a trap: with 30 rows on one prompt and 10
on another, the candidate cuts pooled MAE from 1 to 0.75. Yet it **increases**
MAE by 0.50 if the two prompts get equal weight, and the count of errors of at
least 2 rises from zero to ten. The demo deliberately confounds prompt and rater
agreement to illustrate why subgroup observations are not causal conclusions.
These are invented inputs, not accuracy results. No datasets are bundled.

## Use your own authorized data

Use three UTF-8 CSVs **outside the repository**. Include exactly these headers
and no extra columns. The tiny sketches below show the format, not a runnable
cohort; use the demo for that.

Registry:

```csv
row,author,prompt,partition,rater_a,rater_b
r1,u1,p1,train,,
r2,u2,p2,calibration,,
r3,u3,p3,evaluation,3,4
```

Baseline and candidate, one file per system (same layout):

```csv
row,prediction
r3,6.75
```

```bash
python -m openessayscore compare --registry registry.csv \
  --baseline previous.csv --candidate new.csv --format markdown
```

Omit `--format markdown` for machine-readable JSON. Errors exit 2. On data
validation failures stderr contains a code rather than IDs, filenames or values.
Do not pass raw records as command-line options.

- Before examining outcomes, freeze systems, evaluation population, prompt mix
  and metrics. Include all relevant training and evaluation records; supply
  calibration records when used. Use one common partition manifest describing
  both systems. Transform data locally; no historical holdout reuse for selection.
- Use stable pseudonymous keys: 1–64 lower-case ASCII letters, digits, hyphens or
  underscores, starting with a letter or digit. Never enter names, source text,
  credentials, actual student numbers, dates of birth or private details.
- Partitions must not share authors or prompts. Keys must be unique per file;
  both prediction sets must match the evaluation set **exactly**, in any order.
  The command cannot detect omissions from the registry, aliasing, content
  duplicates or training exposure outside that manifest.
- Ratings are individual integers 0–5, summed to the native 0–10 target. Do
  **not** use the separate draft 20-point rubric. Do not turn missing ratings
  into zero. Prediction columns must be finite scores already bounded to 0–10;
  export after any approved clipping. No silent clipping or rescaling.
- Pooled MAE, signed bias (prediction minus target), and large error counts use
  continuous predictions. Quadratic weighted kappa uses nearest-integer/ties-to-even
  rounding and labels 0–10. A zero denominator gives null, never a perfect score.
  Equal-prompt change averages the mean paired error changes per prompt. Negative
  change favors the candidate. No statistical significance is implied.
- Reports require at least five distinct evaluation authors and omit both
  agreement strata unless each contains at least five distinct authors. This is
  a basic reporting guard, **not anonymization**. Repeated overlapping reports
  can disclose information. Keep reports private by default. Review local aggregates for sensitivity before any
  sharing; never publish the CSVs or learner-level records.

## 中文速览

先执行 `python -m openessayscore compare-demo --format markdown`。
示例只有合成数字。按每篇作文计算新方案看起来更好，但按每个题目等权时反而更差。
正式研究需事先固定两套预测和独立划分。命令会按匿名行号对齐，而不是按文件顺序；
作者或题目跨分区、重复或缺失预测、分数越界时拒绝比较。仅接受两名评阅者各 0–5
分的整体评分，不能换算 20 分草案。只在本地处理授权数字，不导入作文、姓名或学号。
结果不是单篇作文的评阅意见，也不是模型可以上线的依据。

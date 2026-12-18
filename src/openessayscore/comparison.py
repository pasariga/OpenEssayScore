"""Offline, paired cross-prompt analysis. Neither models nor essays are inputs."""
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


REGISTRY = ("row", "author", "prompt", "partition", "rater_a", "rater_b")
PREDICTIONS = ("row", "prediction")
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
GROUP_MIN = 5


class ComparisonError(ValueError):
    """A fixed diagnostic code. No raw field, path or row identifier."""


def _read(path: Path, schema):
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            records = csv.reader(stream, strict=True)
            if tuple(next(records, [])) != schema:
                raise ComparisonError("BAD_HEADER")
            seen = set()
            for fields in records:
                if len(fields) != len(schema) or not ID.fullmatch(fields[0]):
                    raise ComparisonError("BAD_ROW")
                if fields[0] in seen:
                    raise ComparisonError("DUPLICATE_ROW")
                seen.add(fields[0])
                yield fields
    except (csv.Error, OSError, UnicodeError):
        raise ComparisonError("UNREADABLE_CSV") from None


def _evaluation(path):
    holdout = {}
    authors, prompts = {}, {}
    partitions = set()
    for key, author, prompt, split, a, b in _read(path, REGISTRY):
        if split not in {"train", "calibration", "evaluation"}:
            raise ComparisonError("BAD_PARTITION")
        partitions.add(split)
        for token, owners, code in ((author, authors, "AUTHOR_OVERLAP"),
                                    (prompt, prompts, "PROMPT_OVERLAP")):
            if not ID.fullmatch(token):
                raise ComparisonError("INVALID_GROUP")
            if owners.setdefault(token, split) != split:
                raise ComparisonError(code)
        if split != "evaluation":
            if a or b:
                raise ComparisonError("UNNECESSARY_LABEL")
            continue
        if a not in set("012345") or b not in set("012345"):
            raise ComparisonError("NEED_TWO_INTEGER_RATINGS_0_TO_5")
        holdout[key] = (author, prompt, int(a), int(b))
    if not {"train", "evaluation"}.issubset(partitions):
        raise ComparisonError("NEED_TRAIN_AND_EVALUATION")
    if len({row[0] for row in holdout.values()}) < GROUP_MIN:
        raise ComparisonError("TOO_FEW_EVALUATION_AUTHORS")
    return holdout


def _predictions(path, expected):
    result = {}
    for key, raw in _read(path, PREDICTIONS):
        try:
            value = float(raw)
        except ValueError:
            raise ComparisonError("BAD_PREDICTION") from None
        if not math.isfinite(value) or not 0 <= value <= 10:
            raise ComparisonError("BAD_PREDICTION")
        result[key] = value
    if result.keys() != expected.keys():
        raise ComparisonError("PREDICTION_KEY_MISMATCH")
    return result


def _metrics(y, p):
    import numpy as np
    from sklearn.metrics import cohen_kappa_score

    rounded = np.rint(p).astype(int)
    # Equal constant predictions and targets give 0/0, not perfect reliability.
    kappa = None
    if not (np.all(y == y[0]) and np.all(rounded == y[0])):
        kappa = float(cohen_kappa_score(y, rounded, weights="quadratic",
                                        labels=list(range(11))))
    return {"mae": float(np.mean(abs(p - y))), "bias": float(np.mean(p - y)),
            "qwk": kappa, "errors_ge_2": int(np.count_nonzero(abs(p - y) >= 2))}


def compare(registry: Path, baseline: Path, candidate: Path):
    """Return aggregate diagnostics only for ID-aligned, already frozen predictions."""
    import numpy as np

    rows = _evaluation(registry)
    keys = sorted(rows)
    base, new = [_predictions(path, rows) for path in (baseline, candidate)]
    prompts = defaultdict(list)
    agreement = [[], []]
    for i, key in enumerate(keys):
        _, prompt, a, b = rows[key]
        prompts[prompt].append(i)
        agreement[int(a != b)].append(i)
    y = np.array([sum(rows[k][2:]) for k in keys])
    left, right = [np.array([pred[k] for k in keys]) for pred in (base, new)]
    errors = np.abs(right - y) - np.abs(left - y)
    pooled = float(np.mean(errors))
    # Compare the same predictions under two different sampling assumptions.
    prompt_deltas = [float(np.mean(errors[ix])) for ix in prompts.values()]
    macro = float(np.mean(prompt_deltas))
    flags = []
    if len(prompts) < 2:
        flags.append("SINGLE_EVALUATION_PROMPT")
    if (pooled < -1e-12 and macro > 1e-12) or (pooled > 1e-12 and macro < -1e-12):
        flags.append("RANK_REVERSAL_BY_PROMPT_WEIGHTING")
    if not agreement[1]:
        flags.append("NO_DISPUTED_RATINGS")
    if not np.any(y < 6):
        flags.append("NO_TARGET_BELOW_6")
    # Require both sides: exposing the larger side would reveal the smaller by subtraction.
    strata = None
    if all(len({rows[keys[i]][0] for i in ix}) >= GROUP_MIN for ix in agreement):
        strata = {name: {"n": len(ix), "delta_mae": float(np.mean(errors[ix]))}
                  for name, ix in zip(("agree", "disagree"), agreement)}
    else:
        flags.append("RATER_STRATA_WITHHELD")
    return {
        "schema": "openessayscore.paired.v1",
        "scope": "research_diagnostics_only",
        "evaluation_rows": len(keys), "evaluation_prompts": len(prompts),
        "baseline": _metrics(y, left), "candidate": _metrics(y, right),
        "candidate_minus_baseline_mae": {"pooled": pooled, "equal_prompt": macro},
        "rater_strata": strata, "warnings": flags,
    }


def demo():
    """Self-contained, synthetic rank reversal. Not scoring accuracy evidence."""
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        files = [Path(directory) / f"{i}.csv" for i in range(3)]
        registry = [REGISTRY, ("fit", "fit", "fit", "train", "", "")]
        left, right = [], []
        for i in range(40):
            key = f"row{i}"
            major = i < 30
            a, b = (3, 3) if major else (4, 3)
            registry.append((key, f"a{i}", "p1" if major else "p2", "evaluation", a, b))
            left.append((key, a + b - 1))
            right.append((key, a + b if major else a + b - 3))
        for path, records in zip(files, [registry, [PREDICTIONS, *left],
                                            [PREDICTIONS, *reversed(right)]]):
            with path.open("x", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows(records)
        return {**compare(*files), "scope": "synthetic_workflow_not_accuracy_evidence"}


def markdown(report):
    """A local, reviewable evidence sheet. Only fixed labels and aggregate values."""
    def metric(value):
        return "undefined" if value is None else f"{value:.4f}"

    lines = [
        "# OpenEssayScore • Paired prediction comparison",
        "",
        ("**Synthetic workflow example. Not accuracy evidence.**"
         if report["scope"].startswith("synthetic") else
         "**Research diagnostics only. Not validated for grading or automatic decisions.**"),
        "",
        f'{report["evaluation_rows"]} held-out rows across {report["evaluation_prompts"]} prompts.',
        "",
        "| System | MAE ↓ | Signed bias | QWK ↑ | Errors ≥ 2 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("baseline", "candidate"):
        m = report[name]
        lines.append(f'| {name.title()} | {metric(m["mae"])} | {metric(m["bias"])} | '
                     f'{metric(m["qwk"])} | {m["errors_ge_2"]} |')
    delta = report["candidate_minus_baseline_mae"]
    lines.extend([
        "",
        "## Does weighting the prompts change the conclusion?",
        "",
        "Candidate minus baseline MAE (negative favors the candidate):",
        "",
        f'- Every essay has equal weight: **{delta["pooled"]:+.4f}**',
        f'- Every prompt has equal weight: **{delta["equal_prompt"]:+.4f}**',
        "",
    ])
    explanations = {
        "RANK_REVERSAL_BY_PROMPT_WEIGHTING": "The ranking reverses. Check the intended prompt mix.",
        "NO_TARGET_BELOW_6": "No observed target below six. Low-score performance is unknown.",
        "SINGLE_EVALUATION_PROMPT": "Only one evaluation prompt. No between-prompt comparison.",
        "NO_DISPUTED_RATINGS": "No disputed labels. Performance on contested essays is unknown.",
        "RATER_STRATA_WITHHELD": "Both rater groups need at least five distinct authors for a breakdown.",
    }
    lines.extend(f"- {explanations[code]}" for code in report["warnings"])
    if report["rater_strata"]:
        lines.extend(["", "## By rater agreement", ""])
        for name, group in report["rater_strata"].items():
            lines.append(f'- Raters {name} ({group["n"]} rows): MAE change {group["delta_mae"]:+.4f}')
    lines.extend(["", "Two 0–5 ratings summed. Scores on 0–10. QWK rounds ties to even.",
                  "Descriptive, not causal or a significance test. Verify the manifest independently.",
                  "Aggregates may remain sensitive. Review before sharing.", ""])
    return "\n".join(lines)

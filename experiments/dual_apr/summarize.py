"""Validation helpers shared by the classifier report and the generator audit."""

import csv


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        out = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def check(ok, name):
    if not ok:
        raise ValueError(f"Inconsistent experiment: {name}")


def split_hits(m, task):
    """Each 10-class block contains exactly 1,000 examples."""
    hits = [round(rate * 10) for rate in m["by_task"]]
    check(len(hits) == task and all(0 <= v <= 1000 for v in hits), "task matrix")
    check(m["n"] == 1000 * task and m["correct"] == sum(hits), "total counts")
    check(abs(m["top1"] - sum(hits) / (task * 10)) < 1e-5, "top1")
    check(abs(m["new"] - hits[-1] / 10) < 1e-5, "latest accuracy")
    if task > 1:
        check(abs(m["old"] - sum(hits[:-1]) / (10 * (task - 1))) < 1e-5, "old accuracy")
    return {f"hits_t{i + 1}": h for i, h in enumerate(hits)}

"""Export one dataset-by-method matrix per Batch 2 metric (openpyxl)."""

import argparse
import csv
import math
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


METHODS = ("Ours", "Zebra", "EAGLE", "GMixer", "TGN", "DyG", "TFWave")
TRAINING_LABELS = {"timed_out": "TTL", "out_of_memory": "OOM"}
KS = range(3, 8)
QUALITY = {
    "mean_f1": "点 F1", "mean_edge_f1": "边 F1",
    "mean_jaccard": "点 Jaccard", "mean_edge_jaccard": "边 Jaccard",
}
QUERY = "mean_query_s"
UPDATE = "mean_snapshot_update_s"
TRAIN = "offline_training_s"
MEMORY = "peak_gpu_memory_mib"
PHASES = ("load_and_history_peak_mib", "updates_and_queries_peak_mib")
METRICS = {**QUALITY, QUERY: "平均查询时间（秒）", UPDATE: "平均快照更新时间（秒）",
           TRAIN: "离线训练时间（秒）", MEMORY: "峰值显存（MiB）"}
BY_QUERY = (*QUALITY, QUERY)

HEADER = PatternFill("solid", fgColor="FF193750")
BEST = PatternFill("solid", fgColor="FFA4EAC9")
RULE = Border(bottom=Side(style="thin", color="FFD8E3EB"))
CENTER = Alignment(horizontal="center", vertical="center")
STATUS_FONT = Font(name="Calibri", size=11, color="FF586B7A")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(directory):
    main, detail = rows(directory / "comparison.csv"), rows(directory / "per_k.csv")
    overall = {(r["dataset"], r["method"]): r for r in main}
    groups = {k: {(r["dataset"], r["method"]): r for r in detail if int(r["k"]) == k} for k in KS}
    if (not main or len(overall) != len(main) or len(detail) != len(main) * len(KS)
            or any(g.keys() != overall.keys() for g in groups.values())):
        raise ValueError("missing or duplicate dataset/method/k records")
    for key, r in overall.items():
        if (key[1] not in METHODS or r["status"] not in ("complete", "complete_supplemented")
                or any(r["planned_" + t] != r["completed_" + t] for t in ("queries", "snapshot_updates"))):
            raise ValueError(f"expected completed results for {key}")
        samples = sum(int(g[key]["samples"]) for g in groups.values())
        for field in BY_QUERY:
            total = math.fsum(int(g[key]["samples"]) * float(g[key][field])
                              for g in groups.values() if int(g[key]["samples"]))
            if samples != int(r["completed_queries"]) or not math.isclose(total / samples, float(r[field]), abs_tol=1e-14):
                raise ValueError(f"overall and per-k results disagree for {key}, {field}")
        peaks = [int(r[p]) for p in PHASES if r[p]]
        if (int(r[MEMORY]) if r[MEMORY] else None) != max(peaks, default=None):
            raise ValueError(f"phase peaks disagree for {key}")
    return overall


def number_format(field, value):
    if field == MEMORY:
        return "#,##0"
    if field == TRAIN:
        return "#,##0.00"
    if 0 < value < 0.00001:
        return "0.000E+00"
    return "0.00000" if field in QUALITY else "0.000000"


def sheet(wb, field, name, overall, training_labels):
    ws = wb.create_sheet(name)
    ws.freeze_panes = "B2"
    ws.sheet_view.showGridLines = False
    ws.row_dimensions[1].height = 27
    for col, label in enumerate(("数据集", *METHODS), 1):
        ws.column_dimensions[get_column_letter(col)].width = 16
        header = ws.cell(1, col, label)
        header.fill = HEADER
        header.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFFFF")
        header.alignment = CENTER

    datasets = dict.fromkeys(ds for ds, _ in overall)
    for row, ds in enumerate(datasets, 2):
        values = {m: float(overall[ds, m][field]) for m in METHODS
                  if (ds, m) in overall and overall[ds, m][field]}
        if not all(math.isfinite(v) and v >= 0 for v in values.values()):
            raise ValueError(f"invalid {field} for {ds}")
        # Rank unrounded observations only when there are methods to compare.
        best = None
        if len(values) >= 2:
            best = (max if field in QUALITY else min)(values.values())

        ws.row_dimensions[row].height = 24
        label = ws.cell(row, 1, ds)
        label.font = Font(name="Microsoft YaHei", bold=True, color="FF193750")
        label.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        label.border = RULE
        for col, method in enumerate(METHODS, 2):
            value = values.get(method)
            cell = ws.cell(row, col, value)
            cell.border = RULE
            cell.alignment = CENTER
            if value is None:
                if (ds, method) in training_labels:
                    cell.value = training_labels[ds, method]
                    cell.font = STATUS_FONT
                continue
            cell.number_format = number_format(field, value)
            if value == best:
                cell.fill = BEST
                cell.font = Font(name="Calibri", size=11, bold=True, color="FF065538")

    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = ws.page_setup.fitToHeight = 1
    ws.print_options.horizontalCentered = True


def export(directory, output):
    overall = load(directory)
    # A missing measurement for a completed evaluation is not a training failure.
    training_labels = {
        (r["dataset"], r["method"]): TRAINING_LABELS[r["status"]]
        for r in rows(Path(__file__).resolve().parents[1] / "models/index.csv")
        if r["status"] in TRAINING_LABELS and (r["dataset"], r["method"]) not in overall
    }
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.title = "社区搜索实验指标汇总"
    wb.properties.creator = "export_batch2_excel.py"
    for field, name in METRICS.items():
        sheet(wb, field, name, overall, training_labels)
    wb.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="merged results directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.directory / "comparison.xlsx"
    export(args.directory, output)
    print(output)

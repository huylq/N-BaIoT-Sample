from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side


def _style_sheet(ws) -> None:
    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="D9E1F2")
    border = Border(bottom=thin)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    ws.freeze_panes = "A2"

    for column_cells in ws.columns:
        max_length = 0
        column_letter = column_cells[0].column_letter
        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            max_length = max(max_length, len(value))
            cell.alignment = Alignment(vertical="center")
        ws.column_dimensions[column_letter].width = min(max_length + 2, 30)


def export_excel_workbooks(config: dict, outputs: dict, profile_tables: dict, confusion_tables: dict) -> None:
    tables_dir = Path(config["paths"]["tables_dir"])
    metrics_path = tables_dir / "metrics_summary.xlsx"
    rounds_path = tables_dir / "round_logs.xlsx"

    with pd.ExcelWriter(metrics_path, engine="openpyxl") as writer:
        for task_name, task_output in outputs["tasks"].items():
            task_output["comparison_table"].to_excel(writer, sheet_name=f"summary_{task_name}", index=False)
            pd.DataFrame(task_output["local_rows"]).drop(columns=["predictions", "truth", "confusion_matrix"], errors="ignore").to_excel(
                writer, sheet_name=f"local_{task_name}", index=False
            )
            pd.DataFrame(task_output["cross_device_rows"]).drop(columns=["predictions", "truth", "confusion_matrix"], errors="ignore").to_excel(
                writer, sheet_name=f"cross_{task_name}", index=False
            )
            confusion_tables[task_name].to_excel(writer, sheet_name=f"conf_{task_name}")
        for sheet_name, frame in profile_tables.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    with pd.ExcelWriter(rounds_path, engine="openpyxl") as writer:
        for task_name, task_output in outputs["tasks"].items():
            round_rows = []
            for round_row in task_output["federated_rounds"]:
                for client in round_row["clients"]:
                    round_rows.append({
                        "round": round_row["round"],
                        "task": round_row["task"],
                        "mode": round_row["mode"],
                        **round_row["metrics"],
                        **client,
                    })
            pd.DataFrame(round_rows).to_excel(writer, sheet_name=task_name[:31], index=False)

    for workbook_path in [metrics_path, rounds_path]:
        workbook = load_workbook(workbook_path)
        for sheet_name in workbook.sheetnames:
            _style_sheet(workbook[sheet_name])
        workbook.save(workbook_path)

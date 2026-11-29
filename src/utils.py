import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig


def save_convergence_plot(history, path="convergence.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    feas_gen = history.get("feasible_gen")

    ax1.plot(history["best_hard"], label="Best Hard", linewidth=2)
    ax1.plot(history["avg_hard"], label="Avg Hard", linestyle="--", alpha=0.7)
    if feas_gen is not None:
        ax1.axvline(feas_gen, color="red", linestyle=":", linewidth=1.5, label=f"Feasible (gen {feas_gen})")
    ax1.set_title("Hard Constraint Violations")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Violations")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(history["best_soft"], label="Best Soft", linewidth=2, color="green")
    ax2.plot(history["avg_soft"], label="Avg Soft (Feasible Only)", linestyle="--", alpha=0.8, color="orange")
    if feas_gen is not None:
        ax2.axvline(feas_gen, color="red", linestyle=":", linewidth=1.5, label=f"Feasible (gen {feas_gen})")
    if history.get("ls_soft") is not None:
        last_gen = len(history["best_soft"]) - 1
        ax2.scatter(
            [last_gen],
            [history["ls_soft"]],
            color="crimson",
            s=80,
            zorder=5,
            label=f"Post-GA Local Search ({history['ls_soft']:.3f})",
        )
    ax2.set_title("Soft Penalty (Off Requests + Night Std)")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Penalty")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def export_html(schedule, cfg: ScheduleConfig, path="schedule.html"):
    labels = {OFF: "OFF", MORNING: "M", EVENING: "E", NIGHT: "N"}
    colors = {
        OFF: "#f0f0f0",
        MORNING: "#d4edda",
        EVENING: "#fff3cd",
        NIGHT: "#d1ecf1",
    }

    rows = []
    header = (
        "<tr><th>Nurse</th>"
        + "".join(f"<th>D{d+1}</th>" for d in range(cfg.num_days))
        + "<th>Total</th><th>Nights</th></tr>"
    )
    rows.append(header)

    for n in range(cfg.num_nurses):
        tag = " (Sr)" if n in cfg.seniors else ""
        cells = f"<td><b>Nurse {n+1}{tag}</b></td>"
        for d in range(cfg.num_days):
            s = schedule[n, d]
            cells += f'<td style="background:{colors[s]};text-align:center;">{labels[s]}</td>'
        total_shifts = int(np.sum(schedule[n, :] != OFF))
        night_count = int(np.sum(schedule[n, :] == NIGHT))
        cells += f'<td style="text-align:center;"><b>{total_shifts}</b></td>'
        cells += f'<td style="text-align:center;"><b>{night_count}</b></td>'
        rows.append(f"<tr>{cells}</tr>")

    # Daily coverage summary rows for visual verification of hard constraints
    for shift_code, shift_name in [(MORNING, "Total M"), (EVENING, "Total E"), (NIGHT, "Total N")]:
        summary_cells = f'<td class="summary"><b>{shift_name}</b></td>'
        for d in range(cfg.num_days):
            count = int(np.sum(schedule[:, d] == shift_code))
            summary_cells += f'<td class="summary" style="text-align:center;"><b>{count}</b></td>'
        summary_cells += '<td class="summary"></td><td class="summary"></td>'
        rows.append(f"<tr>{summary_cells}</tr>")

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: sans-serif; padding: 20px; }}
  .table-wrap {{ overflow-x: auto; max-width: 100%; }}
  table {{ border-collapse: collapse; width: max-content; min-width: 100%; }}
  th, td {{ border: 1px solid #ccc; padding: 6px 8px; font-size: 13px; white-space: nowrap; }}
  th {{ background: #333; color: #fff; }}
  th:first-child, td:first-child {{ position: sticky; left: 0; z-index: 2; }}
  td:first-child {{ background: #fff; border-right: 2px solid #999; }}
  td.summary {{ background: #e9ecef; border-top: 2px solid #666; }}
</style>
</head>
<body>
  <h2>Generated Nurse Schedule ({cfg.num_nurses} Nurses × {cfg.num_days} Days)</h2>
  <p><b>M</b>: Morning | <b>E</b>: Evening | <b>N</b>: Night | <b>OFF</b>: Day Off | <b>(Sr)</b>: Senior</p>
  <div class="table-wrap">
    <table>
      {"".join(rows)}
    </table>
  </div>
</body>
</html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
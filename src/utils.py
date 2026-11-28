import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import OFF, MORNING, EVENING, NIGHT, SENIORS, NUM_NURSES, NUM_DAYS


def save_convergence_plot(history, path="convergence.png"):
    plt.figure(figsize=(8, 4))
    plt.plot(history, linewidth=2)
    plt.title("GA Convergence")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness Score")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def export_html(schedule, path="schedule.html"):
    labels = {OFF: "OFF", MORNING: "M", EVENING: "E", NIGHT: "N"}
    colors = {
        OFF: "#f0f0f0",
        MORNING: "#d4edda",
        EVENING: "#fff3cd",
        NIGHT: "#d1ecf1",
    }

    rows = []
    header = "<tr><th>Nurse</th>" + "".join(f"<th>D{d+1}</th>" for d in range(NUM_DAYS)) + "</tr>"
    rows.append(header)

    for n in range(NUM_NURSES):
        tag = " (Sr)" if n in SENIORS else ""
        cells = f"<td><b>Nurse {n+1}{tag}</b></td>"
        for d in range(NUM_DAYS):
            s = schedule[n, d]
            cells += f'<td style="background:{colors[s]};text-align:center;">{labels[s]}</td>'
        rows.append(f"<tr>{cells}</tr>")

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: sans-serif; padding: 20px; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 900px; }}
  th, td {{ border: 1px solid #ccc; padding: 8px; }}
  th {{ background: #333; color: #fff; }}
</style>
</head>
<body>
  <h2>Generated Nurse Schedule</h2>
  <p><b>M</b>: Morning | <b>E</b>: Evening | <b>N</b>: Night | <b>OFF</b>: Day Off | <b>(Sr)</b>: Senior</p>
  <table>
    {"".join(rows)}
  </table>
</body>
</html>"""

    with open(path, "w") as f:
        f.write(html)
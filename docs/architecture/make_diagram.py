"""Draw the package architecture as a draw.io file and as a PNG image.

The diagram is defined once below (boxes, lanes, and arrows) and written in
two forms: ``architecture.drawio``, which opens and can be edited in draw.io
(https://app.diagrams.net), and ``architecture.png`` for the README.

Run from the repository root: ``python docs/architecture/make_diagram.py``.
"""

from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT_DIR = Path(__file__).parent
WIDTH, HEIGHT = 1310, 800
COL = [230 + i * 215 for i in range(5)]
BOX_W = 190

STYLES = {
    "module": {"fill": "#e8f0fb", "stroke": "#2a78d6"},
    "external": {"fill": "#f4f3ef", "stroke": "#8a8983"},
    "store": {"fill": "#fdf0e9", "stroke": "#eb6834"},
    "person": {"fill": "#e6f6ef", "stroke": "#1baf7a"},
}


@dataclass(frozen=True)
class Box:
    """One box of the diagram.

    Attributes:
        key: Identifier used by the arrows.
        x: Left edge, in pixels from the left.
        y: Top edge, in pixels from the top.
        w: Width in pixels.
        h: Height in pixels.
        title: First line (bold).
        detail: Further lines.
        kind: ``module``, ``external``, ``store``, or ``person``.
    """

    key: str
    x: int
    y: int
    w: int
    h: int
    title: str
    detail: str
    kind: str = "module"


LANES = [("1  Data and prompts", 30, 150), ("2  Generation", 200, 260), ("3  Evaluation", 480, 260)]
LANE_X, LANE_W = 210, 1090

BOXES = [
    Box("cli", 20, 30, 170, 710, "cli.py", "style-transfer\n<command>\n\nevery step is\none command"),
    Box("logging", 25, 660, 160, 60, "logging_setup.py", "terminal + log file"),
    Box("drive", COL[0], 75, BOX_W, 80, "Google Drive", "data, runs, ratings", "external"),
    Box("download", COL[1], 75, BOX_W, 80, "download.py", "fetch + verify\nSHA-256"),
    Box("data", COL[2], 75, BOX_W, 80, "data.py", "80 passages + gold"),
    Box("prompts", COL[3], 75, BOX_W, 80, "prompts.py", "templates v2\n(frozen)"),
    Box(
        "tool",
        COL[0],
        245,
        BOX_W,
        100,
        "tool.py",
        "the rewrite tool; reuses\nprompts, plans,\nresponses, backends",
    ),
    Box("app", COL[0], 375, BOX_W, 70, "streamlit_app.py", "web app in app/;\nGemini only"),
    Box(
        "collection",
        COL[2],
        245,
        COL[3] + BOX_W - COL[2],
        80,
        "collection.py",
        "tasks, retries, fallback, resume",
    ),
    Box("backends", COL[4], 245, BOX_W, 80, "backends.py", "Gemini API |\nHugging Face"),
    Box("responses", COL[1], 365, BOX_W, 70, "responses.py", "status + cleanup"),
    Box("plans", COL[2], 365, BOX_W, 70, "plans.py", "C-plan check"),
    Box("runs", COL[3], 365, BOX_W, 70, "runs/", "attempts, outputs", "store"),
    Box("models", COL[4], 365, BOX_W, 70, "Models", "Gemini, Qwen, Llama", "external"),
    Box("diagnostics", COL[2], 525, BOX_W, 80, "diagnostics.py", "similarity, names,\nnumbers, copies"),
    Box("rating", COL[3], 525, BOX_W, 80, "rating.py", "blind sheets,\nchecks"),
    Box("rater", COL[4], 525, BOX_W, 80, "Human rater", "one per model", "person"),
    Box("results", COL[3], 640, BOX_W, 70, "results/", "RESULTS.md + charts", "store"),
    Box("analysis", COL[4], 640, BOX_W, 70, "analysis.py", "rates, bootstrap,\nfigures"),
]

# (source, target, polyline in pixels: start, optional bends, end)
ARROWS = [
    ("app", "tool", [(COL[0] + 95, 375), (COL[0] + 95, 345)]),
    ("drive", "download", [(COL[0] + 190, 115), (COL[1], 115)]),
    ("download", "data", [(COL[1] + 190, 115), (COL[2], 115)]),
    ("data", "collection", [(COL[2] + 95, 155), (COL[2] + 95, 245)]),
    ("prompts", "collection", [(COL[3] + 95, 155), (COL[3] + 95, 245)]),
    ("collection", "backends", [(COL[3] + 190, 285), (COL[4], 285)]),
    ("backends", "models", [(COL[4] + 95, 325), (COL[4] + 95, 365)]),
    ("collection", "responses", [(COL[2], 300), (COL[1] + 95, 300), (COL[1] + 95, 365)]),
    ("collection", "plans", [(COL[2] + 95, 325), (COL[2] + 95, 365)]),
    ("collection", "runs", [(COL[3] + 95, 325), (COL[3] + 95, 365)]),
    ("runs", "rating", [(COL[3] + 95, 435), (COL[3] + 95, 525)]),
    ("runs", "diagnostics", [(COL[3] + 40, 435), (COL[3] + 40, 470), (COL[2] + 95, 470), (COL[2] + 95, 525)]),
    ("rating", "rater", [(COL[3] + 190, 565), (COL[4], 565)]),
    ("rater", "analysis", [(COL[4] + 95, 605), (COL[4] + 95, 640)]),
    ("analysis", "results", [(COL[4], 675), (COL[3] + 190, 675)]),
]


def write_drawio(path: Path) -> None:
    """Write the diagram as a draw.io file.

    Args:
        path: The ``.drawio`` file.
    """
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for i, (label, y, height) in enumerate(LANES):
        cells.append(
            f'<mxCell id="lane{i}" value="{escape(label)}" style="rounded=1;arcSize=4;whiteSpace=wrap;html=1;'
            "fillColor=#fcfcfb;strokeColor=#d6d5d0;align=left;verticalAlign=top;spacingLeft=10;"
            f'fontStyle=1;fontColor=#52514e;" vertex="1" parent="1">'
            f'<mxGeometry x="{LANE_X}" y="{y}" width="{LANE_W}" height="{height}" as="geometry"/></mxCell>'
        )
    for box in BOXES:
        style = STYLES[box.kind]
        label = f"<b>{box.title}</b><br>{box.detail}".replace("\n", "<br>")
        value = escape(label, {'"': "&quot;"})
        dashed = "dashed=1;" if box.kind == "external" else ""
        cells.append(
            f'<mxCell id="{box.key}" value="{value}" style="rounded=1;whiteSpace=wrap;html=1;{dashed}'
            f'fillColor={style["fill"]};strokeColor={style["stroke"]};fontColor=#0b0b0b;" '
            'vertex="1" parent="1">'
            f'<mxGeometry x="{box.x}" y="{box.y}" width="{box.w}" height="{box.h}" as="geometry"/></mxCell>'
        )
    for i, (source, target, points) in enumerate(ARROWS):
        (sx, sy), (tx, ty), bends = points[0], points[-1], points[1:-1]
        waypoints = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in bends)
        cells.append(
            f'<mxCell id="edge{i}" style="endArrow=block;html=1;strokeColor=#52514e;" '
            f'edge="1" parent="1" source="{source}" target="{target}">'
            f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx}" y="{sy}" as="sourcePoint"/>'
            f'<mxPoint x="{tx}" y="{ty}" as="targetPoint"/><Array as="points">{waypoints}</Array>'
            "</mxGeometry></mxCell>"
        )
    xml = (
        '<mxfile host="app.diagrams.net"><diagram name="Architecture">'
        f'<mxGraphModel grid="1" gridSize="10" page="1" pageWidth="{WIDTH}" pageHeight="{HEIGHT}">'
        f"<root>{''.join(cells)}</root></mxGraphModel></diagram></mxfile>\n"
    )
    path.write_text(xml, encoding="utf-8")


def write_png(path: Path) -> None:
    """Draw the diagram as a PNG image.

    Args:
        path: The ``.png`` file.
    """
    fig, ax = plt.subplots(figsize=(WIDTH / 100, HEIGHT / 100), dpi=200)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)
    ax.axis("off")
    for label, y, height in LANES:
        ax.add_patch(
            FancyBboxPatch(
                (LANE_X, y),
                LANE_W,
                height,
                boxstyle="round,pad=0,rounding_size=8",
                facecolor="#fcfcfb",
                edgecolor="#d6d5d0",
                linewidth=1,
            )
        )
        ax.text(LANE_X + 12, y + 18, label, fontsize=10, fontweight="bold", color="#52514e", va="center")
    for _, _, points in ARROWS:
        xs, ys = zip(*points, strict=True)
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color="#52514e", linewidth=1.2, zorder=1)
        ax.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                mutation_scale=13,
                color="#52514e",
                linewidth=1.2,
                zorder=1,
            )
        )
    for box in BOXES:
        style = STYLES[box.kind]
        ax.add_patch(
            FancyBboxPatch(
                (box.x, box.y),
                box.w,
                box.h,
                boxstyle="round,pad=0,rounding_size=8",
                facecolor=style["fill"],
                edgecolor=style["stroke"],
                linewidth=1.4,
                linestyle="--" if box.kind == "external" else "-",
                zorder=2,
            )
        )
        lines = 1 + box.detail.count("\n")
        title_y = box.y + 24 if box.key == "cli" else box.y + box.h / 2 - 7 * lines
        ax.text(
            box.x + box.w / 2,
            title_y,
            box.title,
            ha="center",
            va="center",
            fontsize=9.5 if len(box.title) <= 14 else 8.5,
            fontweight="bold",
            zorder=3,
        )
        ax.text(
            box.x + box.w / 2,
            title_y + 11,
            box.detail,
            ha="center",
            va="top",
            fontsize=8,
            color="#52514e",
            linespacing=1.35,
            zorder=3,
        )
    legend = [
        ("module", "package module"),
        ("external", "external service"),
        ("store", "files"),
        ("person", "person"),
    ]
    for i, (kind, label) in enumerate(legend):
        x = LANE_X + 10 + i * 200
        ax.add_patch(
            FancyBboxPatch(
                (x, 763),
                22,
                14,
                boxstyle="round,pad=0,rounding_size=3",
                facecolor=STYLES[kind]["fill"],
                edgecolor=STYLES[kind]["stroke"],
                linestyle="--" if kind == "external" else "-",
            )
        )
        ax.text(x + 30, 770, label, fontsize=8.5, color="#52514e", va="center")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    """Write both forms of the diagram next to this script."""
    write_drawio(OUT_DIR / "architecture.drawio")
    write_png(OUT_DIR / "architecture.png")


if __name__ == "__main__":
    main()

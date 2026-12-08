"""Generate architecture.png showing the LangGraph workflow and tools."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "architecture.png"


def box(ax, x, y, w, h, text, color, edge="#243447", fontsize=9):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.4,
        edgecolor=edge,
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#17202a",
        wrap=True,
    )


def arrow(ax, start, end, color="#394b59", style="-|>", connectionstyle="arc3"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            linewidth=1.5,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(15, 9.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        8,
        9.75,
        "Customer Churn Retention Agent — LangGraph Workflow",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#17202a",
    )

    box(
        ax,
        5.3,
        8.45,
        5.4,
        0.85,
        "Command-line chat interface\n(src/main.py)\nshows the final answer or question",
        "#dbeafe",
        fontsize=8.6,
    )

    container = FancyBboxPatch(
        (0.8, 4.55),
        14.4,
        3.45,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        linewidth=2,
        edgecolor="#1f618d",
        facecolor="#f4f9ff",
    )
    ax.add_patch(container)
    ax.text(
        1.1,
        7.8,
        "LangGraph StateGraph — max five LLM decision cycles",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#1f618d",
    )

    box(ax, 1.6, 6.35, 3.3, 0.95, "LLM Node\nreads state + tool results\nreturns JSON decision", "#c8e6c9")
    box(ax, 6.25, 6.35, 3.4, 0.95, "Conditional Router\ncall_tool | ask_user |\nfinal_answer | error", "#fff2cc")
    box(ax, 10.55, 6.2, 3.5, 1.05, "Tool Node\nexecutes only the selected\ntool, returns JSON result", "#c8e6c9")
    box(ax, 6.25, 5.0, 3.4, 0.8, "Limit Finalizer\ndeterministic grounded summary", "#f8cbad")

    box(ax, 1.0, 2.55, 3.7, 1.15, "ML Tool\npredict_churn()\nexisting Random Forest", "#d5f5e3")
    box(ax, 6.1, 2.55, 3.7, 1.15, "ChromaDB Tool\nsemantic_search()\nretention documents", "#d5f5e3")
    box(ax, 11.2, 2.55, 3.7, 1.15, "Neo4j Tool\ncheck_offers()\nsegment + eligibility", "#d5f5e3")

    box(ax, 1.0, 0.9, 3.7, 0.95, "models/churn_model.joblib\nmodel_metadata.json", "#eaecee", fontsize=8.5)
    box(ax, 6.1, 0.9, 3.7, 0.95, "data/chroma_db\n(demo index, built later)", "#eaecee", fontsize=8.5)
    box(ax, 11.2, 0.9, 3.7, 0.95, "Neo4j demo graph\n(setup script, run later)", "#eaecee", fontsize=8.5)

    arrow(ax, (8.0, 8.55), (4.9, 7.3))
    arrow(ax, (4.9, 6.82), (6.25, 6.82))
    arrow(ax, (9.65, 6.82), (10.55, 6.82))
    arrow(ax, (12.3, 7.25), (4.9, 7.05), connectionstyle="arc3,rad=-0.35")
    ax.text(8.0, 7.45, "another decision (iteration < 5)", fontsize=7.8, color="#394b59", ha="center")

    arrow(ax, (11.5, 6.2), (9.65, 5.65), connectionstyle="arc3,rad=0.15")
    ax.text(11.9, 5.72, "iteration = 5", fontsize=8.5, color="#394b59")
    arrow(ax, (9.65, 5.4), (10.2, 8.45), connectionstyle="arc3,rad=0.18")

    arrow(ax, (12.3, 6.2), (3.0, 3.7), connectionstyle="arc3,rad=0.15")
    arrow(ax, (12.3, 6.2), (8.0, 3.7), connectionstyle="arc3,rad=0.05")
    arrow(ax, (12.3, 6.2), (13.0, 3.7), connectionstyle="arc3,rad=-0.05")

    arrow(ax, (2.85, 2.55), (2.85, 1.85))
    arrow(ax, (7.95, 2.55), (7.95, 1.85))
    arrow(ax, (13.05, 2.55), (13.05, 1.85))

    ax.text(
        8,
        0.25,
        "ChromaDB and Neo4j are implemented but NOT populated in Phase 2. Their tools return honest "
        "unavailable/index-not-built errors until the setup scripts are run.",
        ha="center",
        va="center",
        fontsize=8.7,
        color="#7b241c",
    )

    fig.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

"""Draw the system architecture diagram -> reports/figures/architecture.png

Run:  python -m src.make_architecture_diagram
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src import config  # noqa: E402

LANE = {"offline": "#eaf2f8", "online": "#fdf2e9", "batch": "#eafaf1", "monitor": "#f5eef8"}
EDGE = {"offline": "#2471a3", "online": "#ca6f1e", "batch": "#1e8449", "monitor": "#7d3c98",
        "art": "#5d6d7e"}


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=EDGE[kind], lw=1.4))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=7.6,
            weight="bold", color=EDGE[kind])
    ax.text(x + w / 2, y + h - 0.42, body, ha="center", va="top", fontsize=6.1,
            color="#222", linespacing=1.25)


def arrow(ax, p, q, color="#444", style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=1.0,
                                 color=color, ls=ls, connectionstyle=f"arc3,rad={rad}"))


def path(ax, pts, color, ls="-"):
    """Orthogonal connector: polyline through pts with an arrow head on the last leg."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.0, ls=ls)
    arrow(ax, pts[-2], pts[-1], color, ls=ls)


def main():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.6)
    ax.axis("off")

    lanes = [("OFFLINE TRAINING  (once per retrain)", 6.75, 2.45, "offline"),
             ("ONLINE SERVING  (FastAPI, synchronous)", 4.3, 2.3, "online"),
             ("BATCH SCORING  (nightly CLI)", 2.35, 1.8, "batch"),
             ("MONITORING  (scheduled job)", 0.1, 2.1, "monitor")]
    for label, y, h, k in lanes:
        ax.add_patch(FancyBboxPatch((0.1, y), 15.8, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=LANE[k], ec="none"))
        ax.text(0.4, y + h - 0.08, label, fontsize=7, weight="bold", color=EDGE[k], va="top")

    W1, W2, W3, W4 = (0.5, 2.2), (3.0, 2.9), (6.3, 3.2), (9.9, 2.6)
    # offline lane
    oy, oh = 6.95, 1.85
    box(ax, *W1[:1], oy, W1[1], oh, "Raw data", "IBM Telco CSV\n(GitHub mirror)\nMD5-verified\n7,043 customers", "offline")
    box(ax, W2[0], oy, W2[1], oh, "data_pipeline.py",
        "stateless cleaning\nstratified 60/20/20 split\nleakage audit (IDs, twins,\nlabel proxies)", "offline")
    box(ax, W3[0], oy, W3[1], oh, "train.py",
        "Pipeline fit on TRAIN only\n5-fold CV tuning (PR-AUC)\nselect + threshold on VAL\nprior correction", "offline")
    box(ax, W4[0], oy, W4[1], oh, "evaluate.py",
        "TEST touched once\nPR-AUC + bootstrap CI\nRecall@P60, F1-macro\nnet value (USD)", "offline")
    box(ax, 12.9, 4.45, 2.85, 4.35, "artifacts/",
        "model.joblib\n(features → impute/clip/\nscale/one-hot → LR\n→ prior correction)\n\n"
        "fallback_table.json\nreference_profile.json\nmetadata.json\n(version, threshold,\n"
        "lib versions, data MD5)", "art")

    # online lane
    ny, nh = 4.45, 1.7
    box(ax, W1[0], ny, W1[1], nh, "Client", "CRM / call-centre app\nPOST /predict\nPOST /predict/batch\nGET /health", "online")
    box(ax, W2[0], ny, W2[1], nh, "schemas.py (Pydantic)",
        "closed category sets\nnumeric bounds, no NaN/inf\ncross-field rules\n→ 422 with field errors", "online")
    box(ax, W3[0], ny, W3[1], nh, "model_service.py",
        "1. model.joblib\n2. fallback table (rule)\n3. training prior\nsource flag in response", "online")
    box(ax, W4[0], ny, W4[1], nh, "Response + logs",
        "probability, contact flag,\nrisk band, version\nJSON log: rid, ms,\nstatus, source", "online")

    # batch lane
    by, bh = 2.5, 1.35
    box(ax, W1[0], by, W1[1], bh, "Input CSV", "active customer base\n(any size)", "batch")
    box(ax, W2[0], by, W2[1], bh, "predict_batch.py",
        "lenient: impute, ignore\nunseen levels, clip\ndata-quality summary", "batch")
    box(ax, W4[0], by, W4[1], bh, "Scores CSV",
        "customerID, probability,\ncontact, source,\nversion, timestamp", "batch")

    # monitoring lane (flows right -> left)
    my, mh = 0.25, 1.6
    box(ax, W4[0], my, W4[1], mh, "drift.py",
        "PSI + KS (continuous)\nPSI + unseen share\nnull-rate deltas\nscore PSI", "monitor")
    box(ax, W3[0], my, W3[1], mh, "Alert policy",
        "PSI ≥ 0.25 or KS D > 0.10\nunseen / null share > 5%\np95 latency, 5xx, fallback %\n→ page / ticket", "monitor")
    box(ax, W2[0], my, W2[1], mh, "Retrain trigger",
        "matured labels (~30 days):\nPR-AUC drop > 0.05\nor ALERT on 3 runs\n→ rerun train.py", "monitor")

    def right(w):
        return w[0] + w[1]

    # offline flow
    for a, b in ((W1, W2), (W2, W3), (W3, W4)):
        arrow(ax, (right(a), oy + oh / 2), (b[0], oy + oh / 2), EDGE["offline"])
    path(ax, [(W3[0] + 2.6, oy), (W3[0] + 2.6, 6.85), (12.9, 6.85)], EDGE["art"])
    ax.text(11.2, 6.8, "export artifacts", fontsize=5.8, color=EDGE["art"], ha="center", va="top")
    # online flow
    for a, b in ((W1, W2), (W2, W3), (W3, W4)):
        arrow(ax, (right(a), ny + nh / 2), (b[0], ny + nh / 2), EDGE["online"])
    path(ax, [(12.9, 6.42), (W3[0] + 2.0, 6.42), (W3[0] + 2.0, ny + nh)], EDGE["art"], ls="--")
    ax.text(11.2, 6.45, "load once at start-up + self-test", fontsize=5.8, color=EDGE["art"],
            ha="center", va="bottom")
    # batch flow: CLI uses the same ModelService
    arrow(ax, (right(W1), by + bh / 2), (W2[0], by + bh / 2), EDGE["batch"])
    path(ax, [(right(W2), by + 1.0), (W3[0] + 0.8, by + 1.0), (W3[0] + 0.8, ny)], EDGE["batch"])
    path(ax, [(W3[0] + 2.4, ny), (W3[0] + 2.4, by + 0.5), (W4[0], by + 0.5)], EDGE["batch"])
    ax.text(W3[0] + 1.6, by + 0.6, "same\nModelService", fontsize=5.8, color=EDGE["batch"],
            ha="center", va="center")
    # monitoring inputs
    path(ax, [(right(W4), ny + 0.4), (12.65, ny + 0.4), (12.65, 2.15), (12.2, 2.15),
              (12.2, my + mh)], EDGE["monitor"], ls="--")
    ax.text(12.72, 3.3, "prediction log", fontsize=5.8, color=EDGE["monitor"], rotation=90,
            va="center")
    arrow(ax, (W4[0] + 1.0, by), (W4[0] + 1.0, my + mh), EDGE["monitor"], ls="--")
    path(ax, [(14.3, 4.45), (14.3, my + 0.6), (right(W4), my + 0.6)], EDGE["art"], ls="--")
    ax.text(14.38, 2.2, "reference_profile.json", fontsize=5.8, color=EDGE["art"], rotation=90,
            va="center")
    arrow(ax, (W4[0], my + mh / 2), (right(W3), my + mh / 2), EDGE["monitor"])
    arrow(ax, (W3[0], my + mh / 2), (right(W2), my + mh / 2), EDGE["monitor"])
    # retrain loop: left margin, over the top, into train.py
    path(ax, [(W2[0], my + 0.4), (0.25, my + 0.4), (0.25, 9.38), (W3[0] + 1.6, 9.38),
              (W3[0] + 1.6, oy + oh)], EDGE["monitor"], ls=":")
    ax.text(3.0, 9.42, "retrain loop", fontsize=6, color=EDGE["monitor"], va="bottom")

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

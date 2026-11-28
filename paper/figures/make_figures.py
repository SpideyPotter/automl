"""Generate the vector figures for the paper (Fig. 1 architecture, Fig. 2 workflow).

Run inside the trainer pod (matplotlib comes with the NGC image):
    kubectl -n dgx-s-bmu-cse-230480-restricted exec automl-trainer -- \
        python /workspace/paper/figures/make_figures.py
Writes architecture.pdf and workflow.pdf next to this file. Pass --png to
also write PNG previews.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "STIXGeneral",     # Times-like, matches the IEEEtran body font
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 8,
})

# Greyscale-safe palette: fills differ in lightness, not only hue.
INK = "#1f2933"
ZONE = {"client": "#f2f4f7", "ctl": "#e8eef7", "gpu": "#eaf4ec", "vol": "#f7f1e6"}
BOX = {"client": "#ffffff", "ctl": "#ffffff", "gpu": "#ffffff", "vol": "#ffffff", "ext": "#f2f4f7"}
EDGE = {"client": "#6b7280", "ctl": "#3b5b8c", "gpu": "#3d7a4f", "vol": "#8a6a2f", "ext": "#6b7280"}


def zone(ax, x, y, w, h, kind, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=ZONE[kind], ec=EDGE[kind], lw=0.9, ls=(0, (4, 2))))
    ax.text(x + 1.0, y + h - 1.2, title, ha="left", va="top", fontsize=8,
            fontweight="bold", color=EDGE[kind])


def box(ax, x, y, w, h, title, body=None, kind="ctl", fs=7.4, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=BOX[kind], ec=EDGE[kind], lw=lw))
    cx = x + w / 2
    if body:
        ax.text(cx, y + h - 1.1, title, ha="center", va="top", fontsize=fs,
                fontweight="bold", color=INK)
        ax.text(cx, y + (h - 2.6) / 2, body, ha="center", va="center", fontsize=fs - 0.6,
                color=INK, linespacing=1.25)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, linespacing=1.25)
    return (x, y, w, h)


def anchor(b, side, t=0.5):
    x, y, w, h = b
    return {"l": (x, y + h * t), "r": (x + w, y + h * t),
            "t": (x + w * t, y + h), "b": (x + w * t, y)}[side]


def arrow(ax, p, q, label=None, both=False, rad=0.0, lpos=0.5, loff=(0, 0.9),
          color=INK, ls="-", fs=6.6):
    style = "<|-|>" if both else "-|>"
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=0.8,
                                 color=color, ls=ls, shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx = p[0] + (q[0] - p[0]) * lpos + loff[0]
        my = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, color=INK,
                style="italic", bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.9))


def canvas(w_in, h_in, xmax, ymax):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- Fig. 1
def elbow(ax, pts, color=INK, ls="-"):
    """Orthogonal connector through the given points, arrowhead at the end."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=0.8, ls=ls, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, ls=ls)


def architecture():
    fig, ax = canvas(7.0, 4.55, 100, 65)

    zone(ax, 0.5, 19.5, 17.5, 45, "client", "Users and sources")
    zone(ax, 19.5, 19.5, 45, 45, "ctl", "Control plane (head node, FastAPI, Python 3.12)")
    zone(ax, 66, 19.5, 33.5, 45, "gpu", "GPU namespace (quota: 1 MIG slice)")
    zone(ax, 19.5, 0.5, 80, 17, "vol", "Shared volume (hostPath, mounted at /workspace)")

    ui = box(ax, 2, 50, 14.5, 9, "Web UI", "Jinja2, HTMX,\nChart.js", "client")
    cli = box(ax, 2, 39, 14.5, 7.5, "API clients", "JSON over HTTP", "client")
    src = box(ax, 2, 28.5, 14.5, 8, "Dataset sources", "HTTP zip/tar, Roboflow,\nHugging Face, Drive", "ext")
    llm = box(ax, 2, 20.5, 14.5, 6.5, "LLM provider", "via LiteLLM; sees goal\nand dataset aggregates", "ext", fs=7)

    api = box(ax, 21.5, 51.5, 41, 9, "REST routes and SSE streams",
              "studies, experiments, leaderboard, reports, /metrics\n"
              "SSE tails train.log and events.jsonl of each run")
    dsv = box(ax, 21.5, 35.5, 19.5, 13, "Dataset service",
              "fetch, cache by URL hash\nadapters: YOLO, COCO, VOC\nvalidate and repair splits")
    sch = box(ax, 43, 35.5, 19.5, 13, "Scheduler",
              "FIFO queue, run state\nmachine, reconciliation,\nfailure classifier")
    ana = box(ax, 21.5, 21.5, 13, 11, "Analysis layer", "report tools,\nassistant,\nexperiment planner")
    db = box(ax, 36.5, 21.5, 12, 11, "SQLite", "datasets, studies,\nruns (source\nof truth)")
    bk = box(ax, 50.5, 21.5, 12, 11, "K8sBackend", "cluster profile\n(dgx.yaml)")

    k8s = box(ax, 68, 52.5, 29.5, 7, "Kubernetes API",
              "resource quota, Kyverno require-GPU", "gpu")
    pod = box(ax, 68, 22, 29.5, 27, "", None, "gpu", lw=1.2)
    ax.text(68 + 14.75, 47.8, "automl-trainer pod", ha="center", va="top",
            fontsize=7.6, fontweight="bold", color=INK)
    ax.text(68 + 14.75, 45.2, "NGC PyTorch 24.10, Python 3.10, uid 1051", ha="center",
            va="top", fontsize=6.6, color=INK)
    tr = box(ax, 70, 34.5, 25.5, 7, "trainer/train.py", "dispatches to an engine adapter", "gpu", fs=7)
    ul = box(ax, 70, 28.5, 12.3, 5, "Ultralytics", None, "gpu", fs=6.8)
    ax.text(76.15, 27.4, "YOLO, RT-DETR", ha="center", va="top", fontsize=6.2, color=INK)
    tv = box(ax, 83.2, 28.5, 12.3, 5, "Torchvision", None, "gpu", fs=6.8)
    ax.text(89.35, 27.4, "Faster R-CNN, ...", ha="center", va="top", fontsize=6.2, color=INK)
    box(ax, 70, 23, 25.5, 2.6, "NVIDIA H200, MIG 2g.35gb slice", None, "ext", fs=6.6)

    box(ax, 80, 2.5, 17.5, 10.5, "data/ and weights/",
        "datasets cached by URL\nhash; prefetched\ncheckpoints", "vol")
    v2 = box(ax, 21.5, 2.5, 56.5, 10.5, "studies/<study>/runs/<run>/",
             "in: config.yaml        out: train.log, events.jsonl, summary.json, status.json\n"
             "(the only contract between the control plane and the trainer)", "vol")

    # clients and external services
    arrow(ax, anchor(ui, "r"), anchor(api, "l", 0.6), both=True)
    ax.text(19.0, anchor(ui, "r")[1] + 1.6, "HTTP, SSE", ha="center", fontsize=6.2,
            style="italic", color=INK, bbox=dict(fc="white", ec="none", pad=0.3))
    arrow(ax, anchor(cli, "r"), anchor(api, "l", 0.15))
    arrow(ax, anchor(src, "r"), anchor(dsv, "l", 0.35), "download", lpos=0.5, loff=(0, 1.4), fs=6.2)
    arrow(ax, anchor(ana, "l", 0.3), anchor(llm, "r", 0.5))
    # inside the control plane
    arrow(ax, anchor(api, "b", 0.23), anchor(dsv, "t", 0.5))
    arrow(ax, anchor(api, "b", 0.77), anchor(sch, "t", 0.5))
    arrow(ax, anchor(dsv, "b", 0.85), anchor(db, "t", 0.13))
    arrow(ax, anchor(sch, "b", 0.15), anchor(db, "t", 0.75), both=True)
    arrow(ax, anchor(sch, "b", 0.72), anchor(bk, "t", 0.6))
    arrow(ax, anchor(db, "l", 0.5), anchor(ana, "r", 0.5))
    # to the cluster
    elbow(ax, [anchor(bk, "r", 0.85), (65.25, anchor(bk, "r", 0.85)[1]), (65.25, 56.0), (68, 56.0)])
    ax.text(65.25, 44, "create pod", rotation=90, ha="center", va="center", fontsize=6.2,
            style="italic", color=INK, bbox=dict(fc="white", ec="none", pad=0.3))
    arrow(ax, anchor(bk, "r", 0.35), (68, anchor(bk, "r", 0.35)[1]))
    ax.text(65.25, anchor(bk, "r", 0.35)[1] - 1.5, "exec run", ha="center", va="center",
            fontsize=6.2, style="italic", color=INK, bbox=dict(fc="white", ec="none", pad=0.3))
    arrow(ax, anchor(k8s, "b", 0.5), anchor(pod, "t", 0.5), "schedules", lpos=0.5, loff=(4.5, 0), fs=6.2)
    arrow(ax, anchor(tr, "b", 0.24), anchor(ul, "t", 0.5))
    arrow(ax, anchor(tr, "b", 0.76), anchor(tv, "t", 0.5))
    # shared volume
    arrow(ax, anchor(bk, "b", 0.5), (56.5, 13), both=True)
    ax.text(57.6, 15.6, "write config.yaml, poll status.json", ha="left", va="center",
            fontsize=6.2, style="italic", color=INK)
    arrow(ax, (72.5, 22), (72.5, 13), both=True)
    ax.text(73.6, 20.6, "read config; write logs, metrics, weights", ha="left", va="center",
            fontsize=6.2, style="italic", color=INK)
    return fig


# ---------------------------------------------------------------- Fig. 2
def step(ax, x, y, n, text, w=21, h=8.5, kind="ctl"):
    b = box(ax, x - w / 2, y - h / 2, w, h, text, None, kind, fs=7)
    ax.add_patch(plt.Circle((x - w / 2 + 0.2, y + h / 2 - 0.2), 1.45, fc=EDGE[kind], ec="none", zorder=5))
    ax.text(x - w / 2 + 0.2, y + h / 2 - 0.2, str(n), ha="center", va="center",
            fontsize=6.6, color="white", fontweight="bold", zorder=6)
    return b


def decision(ax, x, y, text, w=17, h=10):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, fc="#fff8e6", ec=EDGE["vol"], lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.15)
    return (x - w / 2, y - h / 2, w, h)


def workflow():
    fig, ax = canvas(7.0, 5.1, 100, 76)
    xs = [12.5, 37.5, 62.5, 87.5]
    y1, y2, y3, y4 = 63, 45, 27, 10

    for y, label in [(y1, "Dataset preparation"), (y2, "Experiment definition"),
                     (y3, "Execution on the GPU pod"), (y4, "Results")]:
        ax.text(0.3, y + 6.6, label, ha="left", va="center", fontsize=7.4,
                fontweight="bold", color=EDGE["ctl"])

    s1 = step(ax, xs[0], y1, 1, "Submit dataset link\n(new study)", kind="client")
    s2 = step(ax, xs[1], y1, 2, "Fetch or reuse cache;\nconvert COCO/VOC to YOLO")
    d1 = decision(ax, xs[2], y1, "Layout and\nval split\nvalid?")
    s3 = step(ax, xs[3], y1, 3, "User picks repair:\n80/20 split or\ntest as val", kind="client")

    s4 = step(ax, xs[2], y2, 4, "Dataset ready;\nstatistics stored")
    s5 = step(ax, xs[1], y2, 5, "Define experiments:\nform or AI planner", kind="client")
    s6 = step(ax, xs[0], y2, 6, "Validate against catalog;\nreject bad weights/args")

    s7 = step(ax, xs[0], y3, 7, "Queue runs\n(FIFO by study, position)")
    d2 = decision(ax, xs[1], y3, "Free GPU\nslot?")
    s8 = step(ax, xs[2], y3, 8, "Write config.yaml;\nexec train.py in pod", kind="gpu")
    s9 = step(ax, xs[3], y3, 9, "Train; append epoch\nevents (live curves)", kind="gpu")

    d3 = decision(ax, xs[3], y4, "status.json\nsucceeded?")
    s10 = step(ax, xs[2], y4, 10, "Ingest summary.json;\nupdate leaderboard")
    s11 = step(ax, xs[1], y4, 11, "Study report and\ngrounded assistant")
    s12 = step(ax, xs[0], y4, 12, "Classify failure\n(OOM, weights, stall)", kind="ext")

    A = lambda a, b, **k: arrow(ax, a, b, **k)  # noqa: E731
    A(anchor(s1, "r"), anchor(s2, "l"))
    A(anchor(s2, "r"), anchor(d1, "l"))
    A(anchor(d1, "r"), anchor(s3, "l"), label="no", loff=(0, 1.3))
    A(anchor(s3, "t", 0.5), anchor(d1, "t", 0.5), label="re-validate", rad=0.3,
      lpos=0.5, loff=(0, 4.0))
    A(anchor(d1, "b"), anchor(s4, "t"), label="yes", lpos=0.45, loff=(2.2, 0))
    A(anchor(s4, "l"), anchor(s5, "r"))
    A(anchor(s5, "l"), anchor(s6, "r"))
    A(anchor(s6, "b"), anchor(s7, "t"))
    A(anchor(s7, "r"), anchor(d2, "l"))
    A(anchor(d2, "r"), anchor(s8, "l"), label="yes", loff=(0, 1.3))
    A(anchor(d2, "t", 0.5), anchor(s7, "t", 0.85), label="no: retry next tick", rad=0.55,
      lpos=0.5, loff=(1.0, 4.2))
    A(anchor(s8, "r"), anchor(s9, "l"))
    A(anchor(s9, "b"), anchor(d3, "t"))
    A(anchor(d3, "l"), anchor(s10, "r"), label="yes", loff=(0, 1.3))
    A(anchor(s10, "l"), anchor(s11, "r"))
    A(anchor(d3, "b", 0.5), anchor(s12, "b", 0.5), label="no", rad=-0.06, lpos=0.5, loff=(0, -3.2))
    return fig


if __name__ == "__main__":
    png = "--png" in sys.argv
    for name, make in [("architecture", architecture), ("workflow", workflow)]:
        fig = make()
        fig.savefig(OUT / f"{name}.pdf")
        if png:
            fig.savefig(OUT / f"{name}.png", dpi=170)
        plt.close(fig)
        print("wrote", OUT / f"{name}.pdf")

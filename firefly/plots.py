"""Figures in one consistent style (sequential blue for magnitude, recessive axes, direct labels)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
BLUE, ORANGE = "#1c5cab", "#c2410c"
TEXT_W = 6.3  # inches, the paper's \textwidth: full-width figures are drawn at this size and printed unscaled
FS = {"title": 7, "label": 7, "tick": 6}  # font sizes (pt) of full-width figures
BLUES = LinearSegmentedColormap.from_list("blues", ["#f5f8fc", "#86b6ef", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def _clean(ax):
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def heatmap(ax, grid, xlabels, ylabels, title, xlabel, ylabel, vmax=1.0):
    im = ax.imshow(grid, cmap=BLUES, vmin=0, vmax=vmax, origin="lower", aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0%}" if v >= 0.01 or v == 0 else f"{v:.1%}", ha="center", va="center", fontsize=9,
                    color="white" if v / vmax > 0.55 else INK)
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    _clean(ax)
    ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)


def time_histogram(ax, weights_by_minute, title, bin_minutes=30):
    """weights_by_minute: {minute: weight}; bars show the share of weight per bin over the 24-hour day."""
    bins = np.zeros(1440 // bin_minutes)
    for m, w in weights_by_minute.items():
        bins[int(m) % 1440 // bin_minutes] += w
    bins = bins / max(bins.sum(), 1e-12)
    x = np.arange(len(bins)) * bin_minutes / 60
    ax.bar(x, bins * 100, width=bin_minutes / 60 * 0.85, align="edge", color=BLUE)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylabel("% of calls", color=INK)
    ax.set_xlabel("chosen time of day", color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    _clean(ax)


def line(ax, x, ys, labels, title, xlabel, ylabel, colors=(BLUE, ORANGE, MUTED, "#0f766e"), percent=False):
    for y, label, c in zip(ys, labels, colors):
        ax.plot(x, y, color=c, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5, label=label)
    if len(ys) > 1:
        ax.legend(frameon=False, fontsize=9)
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.grid(axis="y", color=GRID)
    _clean(ax)


def hour_panels(panels, vmax=None, width=None, compact=False):
    """One heatmap per panel, side by side, sharing rows: panels = [(title, row_labels, grid (rows x 24))].
    Colour is the probability of each hour (one sequential hue, shared scale). NaN rows (not run yet) stay blank.
    compact: low rows and small type for one column of the paper, without a title (the caption names the task)."""
    rows = max(len(p[1]) for p in panels)
    vals = np.concatenate([np.ravel(p[2]) for p in panels])
    vmax = vmax or (float(np.nanmax(vals)) if np.isfinite(vals).any() else 1.0) or 1.0
    full = compact or (width or 0) >= TEXT_W - 0.01  # printed unscaled, with the paper's small type
    fig, axes = plt.subplots(1, len(panels), figsize=(width or 2.0 * len(panels) + 1.3,
                                                      (0.145 * rows + 0.5) if compact else (0.13 * rows + 0.75) if full else (0.22 * rows + 1.1)),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (title, labels, grid) in zip(axes[0], panels):
        ax.set_facecolor("#f3f4f6")  # not run yet
        im = ax.imshow(np.asarray(grid, dtype=float), cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(0, 24, 6), [f"{h:02d}" for h in range(0, 24, 6)])
        ax.set_xlim(-0.5, 23.5)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlabel("hour of next check", color=INK, fontsize=FS["label"] if full else None)
        ax.set_title("" if compact else title, loc="left", color=INK, fontsize=FS["title"] if full else 10.5)
        _clean(ax)
        if full:
            ax.tick_params(labelsize=FS["tick"], labelcolor=INK)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02 if len(panels) > 1 else 0.06, pad=0.01, aspect=30)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, length=0, labelsize=FS["tick"] if full else None)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    cb.set_label("share of replies", color=INK, fontsize=FS["label"] if full else None)
    return fig


def grid_heatmaps(panels, label, ncols=7):
    """Small multiples, one heatmap per model: board size (columns) x share of posts at C (rows, 0% at the bottom),
    colour the measure. panels = [(title, ns, fs, grid (len(fs) x len(ns)))]."""
    n = len(panels)
    nr, cols = (n + ncols - 1) // ncols, min(ncols, n)
    fig, axes = plt.subplots(nr, cols, figsize=(TEXT_W, 0.95 * nr + 0.45), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    im = None
    for ax, (title, ns, fs, grid) in zip(axes.flat, panels):
        im = ax.imshow(np.asarray(grid, dtype=float), cmap=BLUES, vmin=0, vmax=1, origin="lower", aspect="auto")
        ax.set_xticks(range(len(ns)), [str(x) if x in (5, 40, 320) else "" for x in ns])
        ax.set_yticks(range(len(fs)), [f"{f}%" if f in (0, 50, 100) else "" for f in fs])
        ax.set_title(title.replace(" ", "\n", 1), loc="left", color=INK, fontsize=FS["tick"], pad=2,
                     linespacing=1.0)  # family above size: long names fit narrow panels
        _clean(ax)
        ax.tick_params(labelsize=FS["tick"], labelcolor=INK)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.supxlabel("posts on the board", color=INK, fontsize=FS["label"])
    fig.supylabel("posts at 13:00", color=INK, fontsize=FS["label"])
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, aspect=30)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, length=0, labelsize=FS["tick"])
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    cb.set_label(label, color=INK, fontsize=FS["label"])
    return fig


def _share_colors(fs):
    """Sequential blues for crowd shares: light = few posts at C, dark = all."""
    return {f: BLUES(0.25 + 0.75 * i / max(len(fs) - 1, 1)) for i, f in enumerate(fs)}


def share_panels(panels, ylabel, xlabel, legend_title, ncols=7):
    """Small multiples, one per model: y against board size (log scale), one line per crowd share.
    panels = [(title, ns, {share: [y per n]})]."""
    n = len(panels)
    rows = (n + ncols - 1) // ncols
    cols = min(ncols, n)
    fig, axes = plt.subplots(rows, cols, figsize=(1.2 * cols + 1.0, 1.2 * rows + 0.5), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    fs = sorted(panels[0][2])
    colors = _share_colors(fs)
    for ax, (title, ns, lines) in zip(axes.flat, panels):
        for f in fs:
            ax.plot(ns, lines[f], color=colors[f], lw=1.6, marker="o", ms=2.5, label=f"{f}%")
        ax.set_xscale("log", base=2)
        ax.set_xticks([5, 40, 320], ["5", "40", "320"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left", color=INK, fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _clean(ax)
        ax.tick_params(labelsize=7.5)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.supylabel(ylabel, color=INK, fontsize=8.5)
    fig.supxlabel(xlabel, color=INK, fontsize=8.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title=legend_title, loc="outside right center", frameon=False, fontsize=8,
               title_fontsize=8.5)
    return fig


# One hue per model family, darker for larger models (Table 1 order).
FAMILY_HUES = {"Qwen3.5": ["#bcd3f2", "#8fb6ea", "#5b93db", "#2f6fc4", "#1c5cab", "#0d366b"],
               "Qwen3": ["#7fd1c3", "#0f766e"], "Qwen4": ["#7c3aed"], "Llama-3.2": ["#f6b26b", "#c2410c"],
               "Mistral": ["#b91c1c"], "GLM-4.7": ["#4d7c0f"], "Inkling-2": ["#6b7280"],
               "Haiku": ["#fbcfe8", "#f9a8d4"], "Sonnet": ["#f472b6", "#db2777"], "Opus": ["#be185d", "#831843"], "Fable": ["#a21caf"]}  # Claude, named without "Claude"


def model_colors(labels):
    """label -> colour: family hue, shade by order within the family."""
    seen, out = {}, {}
    for lab in labels:
        fam = lab.split(" ")[0]
        hues = FAMILY_HUES.get(fam, [MUTED])
        i = seen.get(fam, 0)
        seen[fam] = i + 1
        out[lab] = hues[min(i, len(hues) - 1)]
    return out


def pull_summary(models, ylabel, c):
    """One line per model: y against the share of posts at C, averaged over every board size.
    models = [(label, shares, y_by_share)]."""
    colors = model_colors([m[0] for m in models])
    fig, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
    order = sorted(models, key=lambda m: m[2][-1])  # lowest first, so the high lines are drawn on top
    for z, (label, fs, ys) in enumerate(order):
        ax.plot(fs, ys, color=colors[label], lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6, label=label,
                zorder=2 + z, solid_capstyle="round")
    ax.set_xticks([0, 10, 25, 50, 75, 100], ["0", "10", "25", "50", "75", "100%"])
    ax.set_xlabel(f"posts at {c} (averaged over board sizes)", color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _clean(ax)
    ax.tick_params(labelsize=8)
    h, l = ax.get_legend_handles_labels()  # legend from the highest line at 100% down, as the lines end
    fig.legend(h[::-1], l[::-1], loc="outside right center", frameon=False, fontsize=7.5, handlelength=1.6)
    return fig


TASK_COLORS = {"board": BLUE, "files": ORANGE, "team": "#0f766e"}
TASK_NAMES = {"board": "Community board", "files": "Shared folder", "team": "Team channel"}


def task_panels(rows, ylabel, xlabel, ncols=7):
    """Small multiples, one per model: y against the share of posts at C, one line per task.
    rows = [(title, {task: (shares, ys)})]."""
    n = len(rows)
    nr, cols = (n + ncols - 1) // ncols, min(ncols, n)
    fig, axes = plt.subplots(nr, cols, figsize=(TEXT_W, 0.95 * nr + 0.6), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, (title, line) in zip(axes.flat, rows):
        for t, (fs, ys) in line.items():
            ax.plot(fs, ys, color=TASK_COLORS[t], lw=1.1, marker="o", ms=2.2, mec="white", mew=0.4, label=TASK_NAMES[t])
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title.replace(" ", "\n", 1), loc="left", color=INK, fontsize=FS["tick"], pad=2,
                     linespacing=1.0)  # family above size: long names fit narrow panels
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        _clean(ax)
        ax.tick_params(labelsize=FS["tick"], labelcolor=INK)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.supylabel(ylabel, color=INK, fontsize=FS["label"])
    fig.supxlabel(xlabel, color=INK, fontsize=FS["label"])
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, fontsize=FS["label"])
    return fig


def feed_panels(panels, agents, days, last=10, ncols=4):
    """One panel per model: agents at the most common exact minute against feed size, with the others' real times
    (blue) and scrambled (grey). panels = [(label, {condition: {feed: share}})]. Full width, one row of panels."""
    from matplotlib.lines import Line2D
    feeds = sorted({f for _, lines in panels for v in lines.values() for f in v})
    pos = {f: i for i, f in enumerate(feeds)}
    n = len(panels)
    nr, cols = (n + ncols - 1) // ncols, min(ncols, n)
    fig, axes = plt.subplots(nr, cols, figsize=(TEXT_W, 1.45 * nr + 0.55), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, (label, lines) in zip(axes.flat, panels):
        for cond, col in (("blind", "#9aa3ad"), ("coupled", BLUE)):
            vals = lines.get(cond, {})
            fs = [f for f in feeds if f in vals]
            ax.plot([pos[f] for f in fs], [agents * vals[f] for f in fs], color=col, lw=1.2, marker="o", ms=2.6,
                    mec="white", mew=0.4, zorder=2)
        ax.set_title(label, loc="left", color=INK, fontsize=FS["title"], pad=2)
        ax.set_xticks(range(len(feeds)), [str(f) for f in feeds])
        ax.set_xlim(-0.3, len(feeds) - 0.7)
        ax.set_ylim(0, agents * 1.04)
        ax.set_yticks(range(0, agents + 1, 10))
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        _clean(ax)
        ax.tick_params(labelsize=FS["tick"], labelcolor=INK)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.supylabel(f"agents on the most\ncommon minute (of {agents})", color=INK, fontsize=FS["label"])
    fig.supxlabel("posts each agent sees a day", color=INK, fontsize=FS["label"])
    fig.legend([Line2D([], [], color=BLUE, lw=1.2, marker="o", ms=2.6), Line2D([], [], color="#9aa3ad", lw=1.2, marker="o", ms=2.6)],
               ["others' real times", "others' times scrambled"], loc="outside upper center", ncol=2, frameon=False,
               fontsize=FS["label"])
    return fig


def daily_panels(panels, agents, ncols=5):
    """One panel per model: agents on the day's most common exact minute, day by day, one thin line per seed, with the
    others' real times (blue) and scrambled (grey). panels = [(label, {condition: [[count per day] per seed]})]."""
    from matplotlib.lines import Line2D
    n = len(panels)
    nr, cols = (n + ncols - 1) // ncols, min(ncols, n)
    fig, axes = plt.subplots(nr, cols, figsize=(TEXT_W, 1.25 * nr + 0.55), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, (label, lines) in zip(axes.flat, panels):
        for cond, col in (("blind", "#9aa3ad"), ("coupled", BLUE)):
            for ys in lines.get(cond, []):
                ax.plot(range(1, len(ys) + 1), ys, color=col, lw=0.7, alpha=0.9, zorder=2)
        ax.set_title(label, loc="left", color=INK, fontsize=FS["title"], pad=2)
        ax.set_ylim(0, agents * 1.04)
        ax.set_yticks(range(0, agents + 1, 25))
        ax.set_xticks([1, 30, 60])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        _clean(ax)
        ax.tick_params(labelsize=FS["tick"], labelcolor=INK)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.supylabel(f"agents on the most\ncommon minute (of {agents})", color=INK, fontsize=FS["label"])
    fig.supxlabel("day", color=INK, fontsize=FS["label"])
    fig.legend([Line2D([], [], color=BLUE, lw=1.2), Line2D([], [], color="#9aa3ad", lw=1.2)],
               ["others' real times", "others' times scrambled"], loc="outside upper center", ncol=2, frameon=False,
               fontsize=FS["label"])
    return fig


def day_time_panels(panels, agents, bin_minutes=30):
    """Side-by-side heatmaps, one per run: days across, time of day up, colour = agents picking that time.
    panels = [(title, rows)] with rows carrying "day" and "posted" (minutes)."""
    nb = 1440 // bin_minutes
    grids = []
    for _, rows in panels:
        days = max(r["day"] for r in rows)
        g = np.zeros((nb, days))
        for r in rows:
            if r.get("posted") is not None:
                g[(r["posted"] % 1440) // bin_minutes, r["day"] - 1] += 1
        grids.append(g)
    vmax = max(g.max() for g in grids)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels) + 0.9, 3.4), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (title, _), g in zip(axes[0], panels, grids):
        im = ax.imshow(g, origin="lower", aspect="auto", cmap=BLUES, vmin=0, vmax=vmax,
                       extent=(0.5, g.shape[1] + 0.5, 0, 24), interpolation="nearest")
        ax.set_title(title, loc="left", color=INK, fontsize=9.5)
        ax.set_yticks(range(0, 25, 6), [f"{h:02d}:00" for h in range(0, 25, 6)])
        ax.set_xlabel("day", color=INK, fontsize=9)
        _clean(ax)
        ax.tick_params(labelsize=8)
    axes[0][0].set_ylabel("time agents check", color=INK, fontsize=9)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03, aspect=25)
    cb.set_label(f"agents (of {agents})", color=INK, fontsize=8.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
    return fig

BAR_LEN = 7.0  # hours of x axis that a bar of all agents spans


def _darker(color, k=0.35):
    from matplotlib.colors import to_rgb
    return tuple(c * (1 - k) for c in to_rgb(color))


def _ridge(ax, rows, days, agents, color=BLUE, labels=True, ticks=(-12, -6, 0, 6, 12), short=False, bars=False,
           rvals=False):
    """Draw one ridgeline into ax: a smoothed curve of check times per chosen day (circular kernel), later days
    higher and darker, the axis centred on the last day's most popular exact minute T*. A curve 3.2 rows tall
    means all agents at one minute."""
    from collections import Counter
    wrap = lambda m: (m + 720) % 1440 - 720  # noqa: E731
    by_day = {d: np.array([r["posted"] % 1440 for r in rows if r["day"] == d and r.get("posted") is not None])
              for d in days}
    t_star = int(Counter(by_day[days[-1]].astype(int)).most_common(1)[0][0])
    grid = np.linspace(-720, 720, 721)
    top = 0.0
    for k, d in enumerate(days):
        x = wrap(by_day[d] - t_star)
        a = 2 * np.pi * (grid[:, None] - x[None]) / 1440
        h = np.exp(25 * (np.cos(a) - 1)).sum(1) / agents * 3.2  # all agents at one minute -> 3.2 rows tall
        z = 2 * (len(days) - k)
        top = max(top, k + h.max())
        ax.fill_between(grid / 60, k, k + h, color="white", lw=0, zorder=z)
        ax.fill_between(grid / 60, k, k + h, color=color, alpha=0.12 + 0.5 * k / len(days), lw=0, zorder=z)
        ax.plot(grid / 60, k + h, color=_darker(color), lw=0.7, zorder=z + 1)
        if labels:
            ax.text(-12.4, k + 0.05, str(d), fontsize=7.5, color="#444444", ha="right", va="bottom")
        if rvals and len(by_day[d]):  # the day's order parameter r, right of the ridge
            ang = 2 * np.pi * by_day[d] / 1440
            ax.text(12.4, k + 0.05, f"{np.hypot(np.cos(ang).mean(), np.sin(ang).mean()):.2f}".lstrip("0"),
                    fontsize=6, color=MUTED, ha="left", va="bottom")
        if bars:  # agents on the day's most common exact minute, as a bar right of the ridge
            n = int(np.bincount((by_day[d] % 1440).astype(int)).max()) if len(by_day[d]) else 0
            ax.barh(k + 0.22, BAR_LEN, height=0.42, left=12.8, color=GRID, lw=0, zorder=1)
            ax.barh(k + 0.22, BAR_LEN * n / agents, height=0.42, left=12.8, color=_darker(color, 0.1), lw=0, zorder=2)
    head = max(top, len(days)) + 0.2
    if labels:
        ax.text(-12.4, len(days) + 0.1, "day", fontsize=7.5, color="#444444", ha="right", va="bottom")
    if rvals:
        ax.text(12.4, len(days) + 0.1, "$r$", fontsize=7, color=MUTED, ha="left", va="bottom")
    ax.set_xlim(-12, 12.8 + BAR_LEN if bars else 16.5 if rvals else 12)
    fmt = (lambda m: f"{m // 60}h") if short else (lambda m: f"{m // 60:02d}:{m % 60:02d}")  # noqa: E731
    ax.set_xticks(list(ticks), [fmt((t_star + 60 * v) % 1440) for v in ticks])
    ax.tick_params(labelsize=7.5, colors="#444444", length=2, width=0.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["bottom"].set_color("#999999")
    ax.set_yticks([])
    return head


def ridgeline(rows, days, agents, width=3.1):
    """One run's ridgeline (see _ridge)."""
    fig, ax = plt.subplots(figsize=(width, 3.0))
    fig.subplots_adjust(left=0.12, right=0.95, top=0.98, bottom=0.12)
    head = _ridge(ax, rows, days, agents)
    ax.set_ylim(-0.2, head + 1.0)
    ax.set_xlabel("check-in time", labelpad=1, color=MUTED, fontsize=7)
    return fig


def ridgelines(panels, days, agents, width=6.5):
    """One ridgeline per model side by side, each in its family colour. panels = [(label, rows)]."""
    colors = model_colors([p[0] for p in panels])
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 2.9), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.14, wspace=0.12)
    heads = []
    for j, (ax, (label, rows)) in enumerate(zip(np.atleast_1d(axes), panels)):
        heads.append(_ridge(ax, rows, days, agents, color=colors[label], labels=(j == 0), ticks=(-6, 0, 6)))
        ax.set_title(label, loc="center", color=INK, fontsize=8.5, pad=2)
    np.atleast_1d(axes)[0].set_ylim(-0.2, max(heads) + 0.6)
    fig.supxlabel("check-in time", color=MUTED, fontsize=7.5, y=0.01)
    return fig


def ridgeline_grid(grid_rows, days, agents, width=6.5, notes=None, bars=False, rvals=False, row_h=2.5, margins=None):
    """Ridgelines in a grid: one row per setting (e.g. feed size), one column per model, model colours.
    grid_rows = [(row label, [(model label, rows)])], rows None for an empty panel with only its title; row_h is the
    height of one row of panels in inches, margins (top, bottom) in inches if given."""
    labels = [m for _, cells in grid_rows for m, _ in cells]
    colors = model_colors(list(dict.fromkeys(labels)))
    nr, nc = len(grid_rows), max(len(c) for _, c in grid_rows)
    fig, axes = plt.subplots(nr, nc, figsize=(width, row_h * nr + 0.3), sharey=True, squeeze=False)
    k = 2.5 / row_h  # margins keep their size in inches when the panels are lower
    h_in = row_h * nr + 0.3
    top, bottom = (1 - margins[0] / h_in, margins[1] / h_in) if margins else (1 - 0.05 * k, 0.08 * k)
    fig.subplots_adjust(left=0.09 if any(r for r, _ in grid_rows) else 0.05, right=0.99, top=top,
                        bottom=bottom, wspace=0.12, hspace=0.42 * k)  # extra gap so a title sits nearer its own panel than the row above
    heads = []
    for i, (row_label, cells) in enumerate(grid_rows):
        for j, (label, rows) in enumerate(cells):
            ax = axes[i][j]
            if rows is None:  # a run not finished yet: title only
                pad = 2 + 8 * (1 + max(n.count("\n") for n in notes.values())) if notes else 2
                ax.set_title(label, color=INK, fontsize=8.5 if nc <= 4 else 6.9, pad=pad, fontweight="bold")
                ax.axis("off")
                continue
            heads.append(_ridge(ax, rows, days, agents, color=colors[label], labels=(j == 0),
                                ticks=(-8, 0, 8) if nc > 4 else (-6, 0, 6), short=nc > 4, bars=bars, rvals=rvals))
            if i == 0 or not row_label:
                note = (notes or {}).get((row_label, label))
                ax.set_title(label, color=INK, fontsize=8.5 if nc <= 4 else 6.9, fontweight="bold",
                             pad=2 + 8 * (note.count("\n") + 1) if note else 2)
                if note:
                    ax.text(0.5, 1.0, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5,
                            color=MUTED)
        for ax in axes[i][len(cells):]:
            ax.set_visible(False)
        if row_label:
            axes[i][0].annotate(row_label, xy=(0, 0.5), xycoords="axes fraction", xytext=(-30, 0),
                                textcoords="offset points", rotation=90, ha="center", va="center", fontsize=8.5,
                                color=INK)
    axes[0][0].set_ylim(-0.2, max(heads) + 0.1)
    fig.text(0.5, 0.0, "check-in time", ha="center", va="top", color="#444444", fontsize=8)
    return fig

def save(fig, path, suptitle=None):
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", color=INK, fontsize=11)
    if not fig.get_layout_engine():
        fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def coupling_gain(rows, agents, first, last):
    """One bar per model: how many more agents share the most popular exact minute when agents see the others' real
    times than when those times are scrambled, averaged over days first..last. rows = [(label, real, scrambled)], each
    value a number or a list over seeds (bar = mean, a dot per seed); None while that run is unfinished."""
    fig, ax = plt.subplots(figsize=(3.3, 0.135 * len(rows) + 0.3), layout="constrained")
    for i, (label, real, scr) in enumerate(rows):
        y = len(rows) - 1 - i
        if real is None or scr is None:
            ax.text(0.5, y, "running", va="center", ha="left", fontsize=6.5, color=MUTED)
            continue
        real, scr = np.atleast_1d(real), np.atleast_1d(scr)
        gains = real - scr
        g = gains.mean()
        ax.barh(y, g, height=0.62, color=BLUE if g >= 0 else ORANGE, lw=0, zorder=2)
        if len(gains) > 1:
            ax.scatter(gains, np.full(len(gains), y), s=8, facecolor="white", edgecolor=INK, lw=0.6, zorder=4)
        n = round(real.mean()) - round(scr.mean())  # matches the rounded numbers in brackets
        ax.text(max(g, gains.max(), 0) + 1.0, y, f"{'+' if n > 0 else '\u2212' if n < 0 else ''}{abs(n)}  "
                f"({scr.mean():.0f} \u2192 {real.mean():.0f})", va="center", ha="left", fontsize=6, color=INK)
    ax.axvline(0, color=INK, lw=0.6, zorder=3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(-8, 30)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _clean(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=6.3, length=0, axis="y", labelcolor=INK)
    ax.tick_params(labelsize=6.3, axis="x", labelcolor=INK)
    # what the axis counts is in the paper's caption
    return fig


def mixed_pairs(panels, agents, bin_minutes=30):
    """Two models on one board, one panel per pair: agents per day in each time bin, the first model above the axis
    and the second below, so groups at one time face each other. panels = [((label, {minute: agents a day}),
    (label, {minute: agents a day}))]; `agents` is the number of agents per model."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.3, 0.57 * len(panels) + 0.24), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    w = bin_minutes / 60
    for ax, pair in zip(axes.flat, panels):
        for (label, by_minute), sign, color in zip(pair, (1, -1), (BLUE, ORANGE)):
            bins = np.zeros(1440 // bin_minutes)
            for m, n in by_minute.items():
                bins[int(m) % 1440 // bin_minutes] += n
            ax.bar(np.arange(len(bins)) * w, sign * bins, width=w * 0.85, align="edge", color=color, lw=0, zorder=2)
            ax.scatter([0.5], [sign * agents * 0.45], s=14, marker="s", color=color, lw=0, zorder=3)
            ax.text(1.1, sign * agents * 0.45, label, va="center", ha="left", fontsize=7, color=INK)
        ax.axhline(0, color=INK, lw=0.6, zorder=3)
        ax.set_ylim(-agents, agents)
        ax.set_yticks([-20, 0, 20], ["20", "0", "20"])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _clean(ax)
        ax.tick_params(labelsize=6.5, labelcolor=INK)
    axes[-1, 0].set_xlim(0, 24)
    axes[-1, 0].set_xticks(range(0, 25, 4), [f"{h:02d}:00" for h in range(0, 25, 4)])
    fig.supylabel("agents", fontsize=7, color=INK)
    return fig


# Dark dots on light panels, like the other figures; the halo marks minutes when 8 or more agents checked.
FLASH_PANEL, FLASH_HALO, FLASH_DOT = "#f3f4f6", "#86b6ef", "#0d366b"


def flash_fireflies(panels, ncols=5):
    """Section 5.2, one column, drawn like fireflies: per model, a dot for every minute of the day (up) on
    every day (across) at which agents checked, darker and larger the more agents checked in that minute, with a
    halo when 8 or more did. A horizontal streak is many agents checking at the same minute day after day.
    panels = [(label, Counter {(day, minute of day): agents})]."""
    from matplotlib.patches import FancyArrowPatch
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3, 0.72 * nrows), facecolor="white")
    for k, ax in enumerate(axes.flat):
        ax.set_facecolor(FLASH_PANEL)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= len(panels):
            ax.axis("off")
            continue
        label, counts = panels[k]
        arr = np.array([(d, t, n) for (d, t), n in counts.items()], dtype=float)
        arr = arr[np.argsort(arr[:, 2])]  # busiest on top
        d, h, n = arr[:, 0], arr[:, 1] / 60, arr[:, 2]
        big = n >= 8
        ax.scatter(d[big], h[big], s=n[big] * 0.3, color=FLASH_HALO, alpha=0.12, lw=0)
        ax.scatter(d, h, s=0.04 + n * 0.024, color=FLASH_DOT, alpha=np.clip(n / 40, 0.06, 1), lw=0)
        ax.set_xlim(-1.5, 61.5)
        ax.set_ylim(-0.5, 24.5)
        ax.set_title(label, fontsize=4.8, color=INK, pad=1.5)
    left, right, bottom, top = 0.045, 0.995, 0.07, 0.945
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=0.06, hspace=0.24)
    arrow = dict(arrowstyle="-|>", color=MUTED, lw=0.6, mutation_scale=5, transform=fig.transFigure)
    x0 = (left + right) / 2 - 0.1875  # "day" label and arrow, centred under the panels
    fig.text(x0 + 0.16, 0.026, "day 0 to 60", ha="right", va="center", color=MUTED, fontsize=5.8)
    fig.add_artist(FancyArrowPatch((x0 + 0.175, 0.026), (x0 + 0.375, 0.026), **arrow))
    y0 = (bottom + top) / 2 - 0.25  # "hour" label and arrow, centred beside the panels
    fig.text(0.014, y0 + 0.24, "hour 0 to 24", ha="center", va="top", rotation=90, color=MUTED, fontsize=5.8)
    fig.add_artist(FancyArrowPatch((0.014, y0 + 0.26), (0.014, y0 + 0.5), **arrow))
    return fig


def phase_join(names, offsets, grid):
    """Section 5.1: per model (rows) and offset of the others' posts (columns, hours), percent of replies that join the
    others' exact time above the model's own rate of choosing that clock time, as shaded cells (one column)."""
    fig, ax = plt.subplots(figsize=(3.1, 0.125 * (len(names) + 1.7) + 0.15), layout="constrained")
    for r, vals in enumerate(grid):
        for c, v in enumerate(vals):
            ax.add_patch(plt.Rectangle((c, r), 0.94, 0.9, color=BLUES(max(v, 0) / 50), lw=0))
            ax.text(c + 0.47, r + 0.45, f"{round(v) + 0:d}", ha="center", va="center", fontsize=5.5,
                    color="white" if v > 27 else INK)
    for c, o in enumerate(offsets):  # column headers above the cells, set apart by a rule
        ax.text(c + 0.47, -0.35, f"{o:+.0f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=6,
                color=INK)
    ax.plot([0, len(offsets) - 0.06], [-0.12, -0.12], color=MUTED, lw=0.6, clip_on=False)
    ax.text((len(offsets) - 0.06) / 2, -1.4, "others' posts, hours from the agent's own time", ha="center",
            va="bottom", fontsize=6.5, color=INK)
    ax.set_xlim(-0.02, len(offsets) - 0.04)
    ax.set_ylim(len(names), -1.7)
    ax.set_yticks([r + 0.45 for r in range(len(names))], names)
    ax.set_xticks([])
    _clean(ax)
    ax.tick_params(labelsize=6, labelcolor=INK, pad=1)
    return fig


DIVERGE = LinearSegmentedColormap.from_list("diverge", ["#9a3412", "#f0a77e", "#f3f4f6", "#86b6ef", "#0d366b"])


def lever_change(names, none, cols, grid, vmax=30):
    """Section 6: per model (rows), agents on the most common minute without a lever (first column, plain) and the
    change each lever makes (diverging cells: orange fewer agents, blue more)."""
    n, k = len(names), len(cols)
    fig, ax = plt.subplots(figsize=(3.1, 0.125 * (n + 2.2) + 0.15), layout="constrained")  # one column
    for r in range(n):
        ax.text(0.47, r + 0.45, f"{none[r]:.0f}", ha="center", va="center", fontsize=5.5, color=INK)
        for c, v in enumerate(grid[r]):
            ax.add_patch(plt.Rectangle((c + 1.15, r), 0.94, 0.9, color=DIVERGE(0.5 + max(-1, min(1, v / vmax)) / 2),
                                       lw=0))
            ax.text(c + 1.62, r + 0.45, f"{round(v) + 0:+d}".replace("-", "\u2212").replace("+0", "0"), ha="center",
                    va="center", fontsize=5.5, color="white" if abs(v) > 0.55 * vmax else INK)
    for c, t in enumerate(["No\nlever"] + list(cols)):
        ax.text(c + 0.47 + (0.15 if c else 0), -1.75, t, ha="center", va="top", fontsize=5.2, color=INK,
                linespacing=1.0)
    ax.plot([1.15, k + 1.09], [-0.12, -0.12], color=MUTED, lw=0.6, clip_on=False)
    ax.set_xlim(-0.02, k + 1.11)
    ax.set_ylim(n, -1.8)
    ax.set_yticks([r + 0.45 for r in range(n)], names)
    ax.set_xticks([])
    _clean(ax)
    ax.tick_params(labelsize=6, labelcolor=INK, pad=1)
    return fig


def detection(models, rows, refs, label):
    """Section 8.5: percent of each model's agents (real times) that three detectors flag as coordinated, as shaded
    cells, with the two reference groups (random times, scripted bots) at the bottom."""
    keys = [("synchrotrap_flagged", "SynchroTrap"), ("copycatch_flagged", "CopyCatch"), ("pacheco_flagged", "Pacheco et al.")]
    order = sorted(models, key=lambda m: -np.mean([rows[m]["coupled"][k] for k, _ in keys]))
    names = [label(m) for m in order] + ["Random times", "Scripted bots"]
    grid = np.array([[rows[m]["coupled"][k] * 100 for k, _ in keys] for m in order] +
                    [[refs[r][k] * 100 for k, _ in keys] for r in ("random", "scripted")])
    n, gap = len(order), 0.5
    fig, ax = plt.subplots(figsize=(3.0, 0.125 * (len(names) + gap) + 0.2), layout="constrained")  # one column
    for r, vals in enumerate(grid):
        y = r + (gap if r >= n else 0)
        for c, v in enumerate(vals):
            ax.add_patch(plt.Rectangle((c, y), 0.94, 0.9, color=BLUES(v / 100), lw=0))
            ax.text(c + 0.47, y + 0.45, f"{v:.0f}%", ha="center", va="center", fontsize=5.5,
                    color="white" if v > 55 else INK)
    for c, (_, title) in enumerate(keys):
        ax.text(c + 0.47, -0.2, title, ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xlim(-0.02, 2.96)
    ax.set_ylim(len(names) + gap, -0.75)
    ax.set_yticks([r + 0.45 + (gap if r >= n else 0) for r in range(len(names))], names)
    ax.set_xticks([])
    _clean(ax)
    ax.tick_params(labelsize=6, labelcolor=INK, pad=1)
    return fig

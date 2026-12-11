# for generating visuals for the final paper
# because the min page count is very high >.<
# made by my goat claude code and chatgpt

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from gridworld import TRAINING, TRANSFER, WALL, GREEN_FAR
from gridworld import parse, jump, bfs, at, at_facing, RIGHT, JUMP_LENGTH
from model import posterior, measure, abstract_plan, bamdp_episode

import logging

logging.getLogger("fontTools").setLevel(logging.ERROR)

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "CMU Serif",
                   "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.titleweight": "bold",
})

START = "#B4B4FF"
GREEN = "#008800"
GOAL = "#FFFF66"
GRID = "#AAAAAA"
JUMP_OVER = "#D9F0D9"
ARROW = "#3B4CA8"
JUMP_LAND = "#8FCC8F"
BLUE = "#5555BB"
RED = "#B94A48"
GRAY = "#777777"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close(fig)


def plot_gridworlds():

    fig, axes = plt.subplots(2, 1, figsize=(6, 3.8))

    for ax, rows, title in zip(
        axes,
        [TRAINING, TRANSFER],
        ["(a) Training environment",
         "(b) Transfer environment"]
    ):

        h = len(rows)
        w = len(rows[0])

        for r, row in enumerate(rows):
            for c, tile in enumerate(row):

                y = h - r - 1

                colors = {
                    "@": START,
                    "G": GREEN,
                    "$": GOAL,
                    "#": "#555555",
                    ".": "white"
                }

                color = colors.get(tile, "white")

                ax.add_patch(plt.Rectangle(
                    (c, y), 1, 1,
                    facecolor=color,
                    edgecolor="#AAAAAA"
                ))

                labels = {
                    "@": "S",
                    "G": "G",
                    "$": "X"
                }

                if tile in labels:
                    ax.text(
                        c + 0.5, y + 0.5,
                        labels[tile],
                        ha="center", va="center",
                        fontweight="bold",
                        color="white" if tile == "G" else "black"
                    )

        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontweight="bold", pad=10)

        costs = measure(rows)

        ax.set_xlabel(
            f"Direct: {costs['direct']} steps | "
            f"Green: {costs['use_green']} steps"
        )

        ax.text(
            0.5, -0.12,
            f"Direct: {costs['direct']} steps; "
            f"Green: {costs['use_green']} steps",
            transform=ax.transAxes,
            ha="center"
        )

    save(fig, "01_gridworlds")


def plot_stimuli():
    """
    Bare grid images for human data collection.
    One file per level, no titles and no step counts.
    """

    LEVELS = {
        # rows, panel letter, draw the jump landing?
        "training": (TRAINING[1:], "", True),
        "transfer": (TRANSFER, "B", False),
        "wall": (WALL, "C", False),
        "green_far": (GREEN_FAR, "D", False),
    }

    out = OUT / "stimuli"
    out.mkdir(exist_ok=True)

    colors = {
        "@": START,
        "G": GREEN,
        "$": GOAL,
        "#": "#555555",
        ".": "white",
    }

    labels = {"@": "S", "G": "G", "$": "X"}

    cell = 0.40   # inches per tile

    for name, (rows, letter, show_jump) in LEVELS.items():

        h = len(rows)
        w = len(rows[0])

        fig, ax = plt.subplots(figsize=(w * cell, h * cell))

        for r, row in enumerate(rows):
            for c, tile in enumerate(row):

                y = h - r - 1

                ax.add_patch(plt.Rectangle(
                    (c, y), 1, 1,
                    facecolor=colors.get(tile, "white"),
                    edgecolor=GRID,
                    linewidth=0.7,
                ))

                if tile in labels:
                    ax.text(
                        c + 0.5, y + 0.5,
                        labels[tile],
                        ha="center", va="center",
                        fontweight="bold",
                        color="white" if tile == "G" else "black",
                    )

        if show_jump:

            tiles, start, goal, green = parse(rows)

            landing = jump(tiles, (green[0], green[1], RIGHT))

            if landing is not None:

                # cells the jump passes over: light green wash
                for k in range(1, JUMP_LENGTH):

                    ax.add_patch(plt.Rectangle(
                        (green[0] + k, green[1]), 1, 1,
                        facecolor=JUMP_OVER,
                        edgecolor=GRID,
                        linewidth=0.7,
                    ))

                # the cell it lands on: solid, outlined
                ax.add_patch(plt.Rectangle(
                    (landing[0], landing[1]), 1, 1,
                    facecolor=JUMP_LAND,
                    edgecolor=GREEN,
                    linewidth=2.5,
                ))

                # the jump itself: one arc, same style, spanning the whole hop
                ax.annotate(
                    "",
                    xy=(landing[0] + 0.5, landing[1] + 0.80),
                    xytext=(green[0] + 0.5, green[1] + 0.80),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=ARROW,
                        lw=1.2,
                        mutation_scale=9,
                        connectionstyle="arc3,rad=-0.30",
                        shrinkA=1,
                        shrinkB=1,
                    ),
                    annotation_clip=False,
                )

                # one arrow per walked step
                def walk(x, y, moves):
                    for d in moves:
                        nx, ny = x + d[0], y + d[1]
                        ax.annotate(
                            "",
                            xy=(nx + 0.5, ny + 0.80),
                            xytext=(x + 0.5, y + 0.80),
                            arrowprops=dict(
                                arrowstyle="-|>",
                                color=ARROW,
                                lw=1.2,
                                mutation_scale=9,
                                connectionstyle="arc3,rad=-0.45",
                                shrinkA=1,
                                shrinkB=1,
                            ),
                            annotation_clip=False,
                        )
                        x, y = nx, ny

                s0 = (start[0], start[1], RIGHT)
                _, to_green = bfs(tiles, s0, at_facing(green, RIGHT))
                _, to_goal = bfs(tiles, landing, at(goal))

                walk(start[0], start[1], to_green)
                walk(landing[0], landing[1], to_goal)

        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.set_aspect("equal")
        ax.axis("off")

        if letter:
            ax.set_title(
                letter,
                loc="left",
                fontweight="bold",
                fontsize=14,
                pad=4,
            )

        fig.savefig(
            out / f"{name}.png",
            bbox_inches="tight",
            pad_inches=0.02,
            dpi=300,
        )

        plt.close(fig)


def plot_abstract_mdp():

    fig, ax = plt.subplots(figsize=(7, 2.8))

    positions = {
        "S": 0,
        "G": 2,
        "L": 4,
        "X": 6
    }

    names = {
        "S": "Start",
        "G": "Green",
        "L": "Landing",
        "X": "Goal"
    }

    colors = {
        "S": START,
        "G": GREEN,
        "L": "#EEEEEE",
        "X": GOAL
    }

    # State nodes
    for state, x in positions.items():

        ax.add_patch(plt.Rectangle(
            (x - 0.4, -0.4),
            0.8, 0.8,
            facecolor=colors[state],
            edgecolor=GRAY,
            linewidth=0.8
        ))

        text_color = "white" if state == "G" else "black"

        ax.text(
            x, 0.10, state,
            ha="center", va="center",
            fontsize=14,
            fontweight="bold",
            color=text_color
        )

        ax.text(
            x, -0.19, names[state],
            ha="center", va="center",
            fontsize=9,
            color=text_color
        )

    # Horizontal transitions
    edges = [
        ("S", "G", "Walk to green", r"$g$", GRAY),
        ("G", "L", "Jump", r"$1$", GRAY),
        ("L", "X", "Walk to goal", r"$\theta$", RED)
    ]

    for start, end, label, cost, color in edges:

        x1 = positions[start]
        x2 = positions[end]
        mid = (x1 + x2) / 2

        ax.annotate(
            "",
            xy=(x2 - 0.43, 0),
            xytext=(x1 + 0.43, 0),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=1.5
            )
        )

        ax.text(
            mid, 0.78, label,
            ha="center",
            fontsize=10
        )

        ax.text(
            mid, 0.50, cost,
            ha="center",
            fontsize=12,
            color=color
        )

    # Direct route: rectangular path
    ax.plot(
        [0, 0, 6],
        [-0.4, -1.0, -1.0],
        color=BLUE,
        linewidth=1.5
    )

    ax.annotate(
        "",
        xy=(6, -0.42),
        xytext=(6, -1.0),
        arrowprops=dict(
            arrowstyle="->",
            color=BLUE,
            lw=1.5,
            shrinkA=0,
            shrinkB=0
        )
    )

    ax.text(
        3, -1.35,
        r"Walk directly to goal ($d$)",
        ha="center",
        va="center",
        fontsize=11,
        color=BLUE
    )

    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(-1.65, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")

    save(fig, "02_abstract_mdp")



def plot_beliefs():

    fig, ax = plt.subplots(figsize=(4.5, 3))

    x = np.linspace(0, 8, 500)

    for n, color in zip(
        [0, 1, 4, 10],
        [GRAY, BLUE, GREEN, RED]
    ):

        mean, var = posterior(
            4.0, 1.0, [2] * n
        )

        density = (
            np.exp(-(x - mean)**2 / (2 * var))
            / np.sqrt(2 * np.pi * var)
        )

        label = "Prior" if n == 0 else f"{n} demonstrations"

        ax.plot(x, density, color=color,
                linewidth=1.8, label=label)

    ax.set_xlabel(r"Post-jump cost ($\theta$)")
    ax.set_ylabel("Probability density")
    ax.legend(frameon=False)

    save(fig, "03_bayesian_learning")



def plot_acquisition():

    test = measure(TRANSFER)

    demos = np.arange(11)
    estimates = []

    for n in demos:

        mean, var = posterior(4.0, 1.0, [2] * n)

        green_cost = test["to_green"] + 1 + mean
        estimates.append(green_cost)

    estimates = np.array(estimates)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    ax.plot(
        demos, estimates,
        "o-",
        color=GREEN,
        markersize=4,
        linewidth=1.5,
        label="Estimated green cost",
        zorder=3
    )

    ax.axhline(
        test["direct"],
        color=BLUE,
        linestyle="--",
        linewidth=1.3,
        label="Direct cost"
    )

    ax.axhline(
        test["use_green"],
        color=RED,
        linestyle=":",
        linewidth=1.3,
        label="Actual green cost"
    )

    ax.fill_between(
        demos, estimates, test["direct"],
        where=(
            (estimates < test["direct"])
            & (test["use_green"] > test["direct"])
        ),
        interpolate=True,
        color=RED,
        alpha=0.12,
        linewidth=0
    )

    ax.text(
        7, 7.65,
        "Behavioral fixedness",
        color=RED,
        fontsize=9,
        ha="center",
        va="center"
    )

    ax.set_title(
        "Acquisition of Behavioral Fixedness",
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel("Training demonstrations")
    ax.set_ylabel("Route cost (steps)")

    ax.set_xticks(range(11))
    ax.set_yticks([7, 7.5, 8, 8.5, 9])

    ax.set_xlim(-0.3, 10.3)
    ax.set_ylim(7, 9.25)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        fontsize=8,
        frameon=False
    )

    save(fig, "04_acquisition")




def plot_adaptation():

    test = measure(TRANSFER)

    mean, var = posterior(
        4.0, 1.0, [2] * 4
    )

    means = [mean]
    variances = [var]
    actual_costs = []
    predicted_costs = []

    for trial in range(1, 11):

        predicted, actual, actions, mean, var = (
            bamdp_episode(test, mean, var)
        )

        means.append(mean)
        variances.append(var)
        actual_costs.append(actual)
        predicted_costs.append(predicted)

    threshold = (
        test["direct"] - test["to_green"] - 1
    )

    fig, axes = plt.subplots(
        2, 1, figsize=(4.5, 5)
    )

    # Panel A: belief updating

    trials = np.arange(len(means))

    axes[0].plot(
        trials, means, "o-",
        color=GREEN, label="Posterior mean"
    )

    axes[0].axhline(
        threshold,
        linestyle="--", color=GRAY,
        label="Decision threshold"
    )

    axes[0].axhline(
        test["to_goal"],
        linestyle=":", color=RED,
        label="True post-jump cost"
    )

    axes[0].set_ylabel(r"Learned cost ($\theta$)")
    axes[0].set_xlabel("Completed transfer trials")
    axes[0].set_title("(a) Belief adaptation")
    axes[0].legend(frameon=False)

    # Panel B: realized performance

    axes[1].step(
        range(1, 11), actual_costs,
        where="mid", color=GREEN,
        label="Actual cost"
    )

    axes[1].plot(
        range(1, 11), predicted_costs,
        "o--", color=BLUE,
        label="Predicted cost"
    )

    axes[1].set_xlabel("Transfer trial")
    axes[1].set_ylabel("Route cost (steps)")
    axes[1].set_title("(b) Behavioral adaptation")
    axes[1].legend(frameon=False)

    save(fig, "05_adaptation")


# def plot_fixedness_heatmap():

#     from matplotlib.colors import ListedColormap
#     from matplotlib.patches import Patch

#     mean, _ = posterior(4.0, 1.0, [2] * 4)

#     outcomes = np.zeros((9, 9))

#     for g in range(9):
#         for l in range(9):

#             predicted = g + 1 + mean
#             actual = g + 1 + l

#             chooses_green = predicted < 8

#             if chooses_green and actual > 8:
#                 outcomes[l, g] = 2

#             elif chooses_green:
#                 outcomes[l, g] = 1

#             elif actual < 8:
#                 outcomes[l, g] = 3

#             else:
#                 outcomes[l, g] = 0

#     cmap = ListedColormap([
#         "#CBD5E1",
#         "#76B692",
#         "#C66B63",
#         "#D8B477"
#     ])

#     fig, ax = plt.subplots(figsize=(5, 4.5))

#     ax.imshow(
#         outcomes,
#         origin="lower",
#         cmap=cmap,
#         vmin=0, vmax=3
#     )

#     ax.set_xticks(range(9))
#     ax.set_yticks(range(9))

#     ax.set_xlabel("Distance to green (steps)")
#     ax.set_ylabel("Actual post-jump cost (steps)")

#     ax.add_patch(plt.Rectangle(
#         (3.5, 3.5), 1, 1,
#         fill=False, edgecolor="black",
#         linewidth=2
#     ))

#     labels = [
#         "Optimal direct route or tie",
#         "Beneficial green use",
#         "Behavioral fixedness",
#         "Missed beneficial green route"
#     ]

#     ax.legend(
#         handles=[
#             Patch(facecolor=cmap(i), label=labels[i])
#             for i in range(4)
#         ],
#         loc="upper center",
#         bbox_to_anchor=(0.5, -0.18),
#         frameon=False
#     )

#     save(fig, "06_fixedness_heatmap")


def plot_fixedness_heatmap():

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(
        2, 2, figsize=(7, 7),
        sharex=True, sharey=True
    )

    cmap = ListedColormap([
    "#B4B4FF",  # Optimal direct
    "#9DD59D",  # Optimal green
    "#E99A9A",  # Behavioral fixedness
    "#FFFF88"   # Missed benefit
    ])

    direct = measure(TRANSFER)["direct"]

    for ax, n in zip(axes.flat, [0, 1, 4, 10]):

        mean, var = posterior(4.0, 1.0, [2] * n)

        outcomes = np.zeros((9, 9))

        for g in range(9):
            for l in range(9):

                predicted_green = g + 1 + mean
                actual_green = g + 1 + l

                chooses_green = predicted_green < direct

                if chooses_green and actual_green > direct:
                    outcomes[l, g] = 2

                elif chooses_green:
                    outcomes[l, g] = 1

                elif actual_green < direct:
                    outcomes[l, g] = 3

                else:
                    outcomes[l, g] = 0

        ax.imshow(
            outcomes,
            origin="lower",
            cmap=cmap,
            vmin=0,
            vmax=3
        )

        ax.set_title(
            f"{n} demonstrations "
            rf"($\theta={mean:.2f}$)"
        )

        ax.set_xticks(range(9))
        ax.set_yticks(range(9))

        # Highlight original transfer environment
        ax.add_patch(plt.Rectangle(
            (3.5, 3.5), 1, 1,
            fill=False,
            edgecolor="black",
            linewidth=2
        ))

    fig.supxlabel(
        "Distance from start to green (steps)",
        y=0.105
    )

    fig.supylabel(
        "Actual post-jump cost (steps)",
        x=0.075
    )

    labels = [
        "Optimal direct route",
        "Optimal green route",
        "Behavioral fixedness",
        "Missed beneficial green route"
    ]

    fig.legend(
        handles=[
            Patch(facecolor=cmap(i), label=labels[i])
            for i in range(4)
        ],
        loc="lower center",
        ncol=2,
        frameon=False
    )

    fig.tight_layout(rect=[0.03, 0.09, 1, 1])

    fig.savefig(
        OUT / "06_fixedness_heatmap.png",
        bbox_inches="tight",
        dpi=300
    )

    plt.close(fig)


if __name__ == "__main__":

    plot_gridworlds()
    plot_stimuli()
    plot_abstract_mdp()
    plot_beliefs()
    plot_acquisition()
    plot_adaptation()
    plot_fixedness_heatmap()

    print("All figures saved to figures/")

    # run python visualize.py to get it btw

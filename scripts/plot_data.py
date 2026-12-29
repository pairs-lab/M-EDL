"""Prints the coordinates of the curves in Figs. 3 and 4 from the result files.

usage: plot_data.py
"""

from summary import (
    DAC,
    FEW,
    ISO,
    LATES,
    PTS,
    WEIGHTS,
    A,
    M,
    O,
    c,
    d,
    few,
    prior,
    sev,
)

line = lambda points: "".join(
    f"({x:g},{y:.2f})" if isinstance(x, int) else f"({x:.2f},{y:.2f})" for x, y in points
)
FIVE, SIZES, DRAWN = (
    (DAC, LATES, ISO, PTS, M),
    (100, 250, 500, 1000, 2500),
    ("clean", "severity 3", "severity 5"),
)
# Fig. 3, analysis of the prior strength on the Re-EDL networks. Groups with an ideal value below 0.3 lie outside
# the axes.
near = lambda x: int(round(x))
ideal = (
    {
        s: line((near(r["evidence"]), r["ideal"]) for r in A["reedl"]["network"][s] if r["ideal"] >= 0.3)
        for s in DRAWN
    }
    if A["reedl"]
    else {}
)
thirds = (
    {
        s: line(
            (near(g[i]["evidence"]), g[i]["ideal"])
            for g in A["reedl"]["novelty at equal evidence"]
            if g[i]["ideal"] >= 0.3
        )
        for i, s in enumerate(("low novelty", "middle novelty", "high novelty"))
    }
    if A["reedl"]
    else {}
)
groups = A["reedl"]["M-EDL"]["all"] if A["reedl"] else []
learned, rule = line((r["novelty"], r["ideal"]) for r in groups if r["ideal"] >= 0.3), line(
    (r["novelty"], r["chosen"]) for r in groups
)
# Fig. 4, calibration
trade = {m: line((float(c(m, "ece", w=w)), d(m, "ece", w=w)) for w in WEIGHTS) for m in FIVE}
severity = {m: line((s, sev(m, s)) for s in range(1, 6)) for m in (O, *FIVE)}
labels = {m: line((k, few(m, k)) for k in SIZES) for m in FIVE} if FEW["reedl"] else {}
strength = [
    f"{x:g} {q[2]:.2f} {q[3] - q[2]:.2f} {q[2] - q[1]:.2f}"
    for x, q in zip((0, 1, 2, 3, 4, 5, 6.1, 7.2), [prior(s) for s in (0, 1, 2, 3, 4, 5, "c100", "svhn")])
]

if __name__ == "__main__":
    for name, part in (
        ("3b", ideal),
        ("3c", thirds),
        ("3d", {"ideal": learned, "rule": rule}),
        ("4a", trade),
        ("4b", severity),
        ("4c", labels),
    ):
        for m, points in part.items():
            print(name, m, points)
    print("4d", r"\\ ".join(strength))

"""Can the cheese be seen from H (the start cell) in the cue and food game? 15 Dec 2026. Geometry only, no simulator.

A view from H = any point where the agent's centre can stand in the start cell (+-0.39 m), in any direction. The cheese = its whole
footprint (0.30 x 0.22 m). Seen = any straight line between the two that crosses no wall block (walls are taller than the eye).
python experiments/pointmaze_ego/check_hidden_food.py
"""
import itertools

MEDIUM = "########\\#OO##OO#\\#OO#OOO#\\##OOO###\\#OO#OOO#\\#O#OO#O#\\#OOO#OG#\\########".split("\\")
wall = lambda r, c: MEDIUM[round(r)][round(c)] == "#"             # block (r, c) covers r +- 0.5, c +- 0.5
H, ARMS = (3, 3), dict(A=(1, 6), B=(5, 6))


def clear(p, q, n=600):
    return not any(wall(p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n) for k in range(n + 1))


def grid(c, h, k):
    return [c - h + 2 * h * i / (k - 1) for i in range(k)]


def seen_share(spot, home=H, half=(0.15, 0.11)):
    eyes = list(itertools.product(grid(home[0], 0.39, 9), grid(home[1], 0.39, 9)))
    body = list(itertools.product(grid(spot[0], half[0], 5), grid(spot[1], half[1], 5)))
    return sum(any(clear(e, b) for b in body) for e in eyes) / len(eyes)


if __name__ == "__main__":
    print("\n".join(MEDIUM))
    for nm, (r, c) in ARMS.items():
        print(f"{nm} yesterday's spot (+0.3 along the row): seen from {seen_share((r, c + 0.3)):.0%} of the places in H")
        for dr, dc in ((0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3), (0.3, 0.3), (0.3, -0.3), (-0.3, 0.3), (-0.3, -0.3)):
            print(f"   offset ({dr:+.1f}, {dc:+.1f}) seen {seen_share((r + dr, c + dc)):.0%}")
    print("free cells where a cheese against any side is never seen from H:")
    for r, c in itertools.product(range(8), range(8)):
        if not wall(r, c):
            s = [seen_share((r + a, c + b)) for a, b in ((0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3), (0, 0))]
            print((r, c), "hidden" if max(s) == 0 else f"seen, worst {max(s):.0%}")

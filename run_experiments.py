"""Run the attack against every defense and write results/results.md + results/tradeoff.png.

    python run_experiments.py            # ~1 minute on a laptop
    python run_experiments.py --quick    # smaller dataset, for CI
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vrks import defenses as D
from vrks.attack import KeystrokeInference
from vrks.sim import User, simulate
from vrks.words import WORDS

OUT = Path(__file__).parent / "results"


def make_sessions(rng, n_users, n_sentences, words_per_sentence=6):
    sessions = []
    for _ in range(n_users):
        user = User.random(rng)
        for _ in range(n_sentences):
            sessions.append(simulate(" ".join(rng.choice(WORDS, words_per_sentence)), user, rng))
    return sessions


def word_accuracy(model, sessions):
    hit = total = 0
    for s in sessions:
        truth = s.text.split()
        guess = model.recover_words(s, WORDS)
        if len(guess) == len(truth):
            hit += sum(g == t for g, t in zip(guess, truth))
        total += len(truth)
    return hit / total


def distortion(defense, sessions):
    """Usability cost: RMS change (degrees) the defense introduces in the pose stream."""
    return float(np.sqrt(np.mean(np.concatenate([(defense(s).pose - s.pose).ravel() ** 2 for s in sessions]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n_train, n_test = (12, 6) if args.quick else (40, 15)
    train = make_sessions(rng, n_train, 8)   # attacker's own recordings (other people)
    test = make_sessions(rng, n_test, 6)     # victims never seen in training

    identity = lambda s: s
    identity.__name__ = "none (baseline)"
    defs = [identity,
            D.gaussian_noise(0.5), D.gaussian_noise(1.0), D.gaussian_noise(2.0),
            D.quantize(1.0), D.quantize(2.0),
            D.downsample(10),
            D.compose(D.downsample(10), D.gaussian_noise(1.0))]

    rows = []
    for d in defs:
        # Adaptive attacker: retrains on data passed through the same defense.
        model = KeystrokeInference(seed=args.seed).fit([d(s) for s in train])
        dtest = [d(s) for s in test]
        r = model.evaluate(dtest)
        r.update(defense=d.__name__, words=word_accuracy(model, dtest), distortion=distortion(d, test))
        rows.append(r)
        print(f"{r['defense']:32} seg={r['segmentation_recall']:.2f} top1={r['top1']:.3f} "
              f"top3={r['top3']:.3f} words={r['words']:.3f} cost={r['distortion']:.2f}°")

    OUT.mkdir(exist_ok=True)
    lines = ["| Defense | Keystrokes segmented | Key top-1 | Key top-3 | Words recovered | Pose distortion (RMS °) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['defense']} | {r['segmentation_recall']:.0%} | **{r['top1']:.1%}** | {r['top3']:.1%} | "
                     f"{r['words']:.1%} | {r['distortion']:.2f} |")
    lines.append(f"\nRandom guessing: {rows[0]['chance']:.1%} per key. Train: {n_train} users, test: {n_test} unseen users, seed {args.seed}.")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for r in rows:
            below = "+" in r["defense"] or r["defense"].startswith("noise σ=1")
            ax.scatter(r["distortion"], r["words"] * 100, s=60, zorder=3)
            ax.annotate(r["defense"], (r["distortion"], r["words"] * 100), textcoords="offset points",
                        xytext=(6, -12 if below else 5), fontsize=8)
        ax.set_xlabel("Usability cost: pose distortion added (RMS degrees)")
        ax.set_ylabel("Words fully recovered by attacker (%)")
        ax.set_title("Head-motion keylogging: privacy vs. usability of defenses")
        ax.set_ylim(-2, max(r["words"] for r in rows) * 100 + 8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "tradeoff.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()

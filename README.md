# VR Keystroke Side-Channel: Can an app read what you type from how your head moves?

A reproducible simulation of a **head-motion keystroke-inference attack** on VR virtual keyboards, plus a privacy-versus-usability evaluation of the defenses proposed in the literature.

It grew out of my MSc thesis, a [systematic review of security threats in immersive systems](https://github.com/kavariamin/xr-security-survey), where motion side channels stood out as one of the most practical privacy threats.

![CI](https://github.com/kavariamin/vr-keystroke-sidechannel/actions/workflows/ci.yml/badge.svg) ![python](https://img.shields.io/badge/python-3.10+-blue) ![sklearn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

![tradeoff](results/tradeoff.png)

## Threat model

- The victim types on a virtual keyboard in one app, for example a password in a browser.
- A **malicious app or WebXR page** runs alongside and reads **head orientation**. Head pose is available to any running XR app, and to WebXR pages in an immersive session, without any dedicated permission.
- The attacker **never sees the victim's data during training**. It trains on recordings of *other* people and is tested on 15 unseen users.
- The attacker is **adaptive**: for each defense, it retrains on data passed through that same defense.

## How the attack works

```mermaid
flowchart LR
    A[Head pose stream<br/>yaw, pitch @ 72 Hz] --> B[Low-pass filter +<br/>adaptive speed threshold]
    B --> C[Dwell segments<br/>= candidate keystrokes]
    C --> D[Per-session normalised features<br/>position, deltas, ranks]
    D --> E[Random forest<br/>27-way key classifier]
    E --> F[Dictionary decoding<br/>most likely word per chunk]
```

The simulator (`vrks/sim.py`) models the effects that make this attack possible and hard:

- The head rotates only **part of the way** toward each key (the eyes do the rest), and that fraction **varies per user**.
- Moves between keys follow **minimum-jerk** trajectories, followed by a short dwell on each key.
- Each user has a personal resting-posture bias, aiming error, **physiological tremor** and IMU noise.

## Results

| Defense | Keystrokes segmented | Key top-1 | Key top-3 | Words recovered | Pose distortion (RMS °) |
|---|---|---|---|---|---|
| none (baseline) | 84% | **88.0%** | 99.5% | 43.1% | 0.00 |
| noise σ=0.5° | 54% | **80.1%** | 98.0% | 6.1% | 0.50 |
| noise σ=1.0° | 36% | **72.6%** | 95.6% | 3.7% | 1.00 |
| noise σ=2.0° | 24% | **60.3%** | 87.1% | 1.1% | 2.00 |
| quantize 1.0° | 69% | **84.1%** | 98.9% | 28.0% | 0.29 |
| quantize 2.0° | 35% | **68.2%** | 93.6% | 13.7% | 0.59 |
| rate limit 10 Hz | 71% | **86.7%** | 99.4% | 23.9% | 0.71 |
| rate limit 10 Hz + noise σ=1.0° | 33% | **73.7%** | 94.9% | 3.0% | 1.23 |

Random guessing is 3.7% per key. Key accuracy is measured on the keystrokes the attacker managed to segment.

### Takeaways

1. **Without defenses the leak is severe.** On average, head motion alone identifies the typed key 88% of the time, and 4 in 10 whole words are recovered **across users the model has never seen**.
2. **Defenses mostly break segmentation, not classification.** Once a keystroke is isolated it is still classified well (60–87%). Noise works because it hides *when* keys are pressed, which wrecks word recovery.
3. **Rate limiting and quantization are cheap but weak.** They are fine against casual sniffing, but an adaptive attacker still recovers a quarter of the words.
4. **Defense in depth is needed.** Modest noise (σ ≈ 0.5–1°) brings word recovery to about 5%. That is still non-zero, so OS-level controls belong on top: *no background access to pose while a system keyboard is open.*

## Run it

```bash
pip install -r requirements.txt
python run_experiments.py            # full run (~1 min), regenerates results/
python run_experiments.py --quick    # smaller dataset
pytest -v
```

## Repository layout

| Path | What it is |
|---|---|
| `vrks/sim.py` | Virtual keyboard geometry, user model and head-pose generator |
| `vrks/attack.py` | Keystroke segmentation, feature extraction, classifier and word decoding |
| `vrks/defenses.py` | Noise injection, quantization, rate limiting and composition |
| `run_experiments.py` | Runs the evaluation and writes `results/` |

## Limitations

This is a **simulation**, so the numbers are an upper bound on what a real attack would achieve. Real typing includes corrections, controller and hand-tracking input, and much more variety between people. The goal is to compare defenses under one controlled, reproducible threat model, not to claim real-world accuracy. Validating on recorded headset data, for example with WebXR, is the natural next step.

## Related work

These attacks are studied in, among others:

- *Going through the motions: AR/VR keylogging from user head motions*
- *VR-Spy: A Side-Channel Attack on Virtual Key-Logging in VR Headsets*
- *VRKeyLogger: Virtual keystroke inference attack via eavesdropping controller usage pattern in WebVR*
- *Privacy Leakage via Unrestricted Motion-Position Sensors in the Age of Virtual Reality*

## License

MIT

"""Guardrails: catch accidental changes to the project's core before they reach GitHub.

Two kinds of protection, both checked by `tests/test_guardrails.py` on every test run and on
GitHub for every push and pull request:

1. **Protected files.** Every committed file in `results/` and `configs/` has its SHA-256
   fingerprint stored in `tests/guard/protected_files.json`. If a result is edited, deleted or
   added, the fingerprints no longer match and the test fails. This protects our real numbers
   (rule: never invent results) and the settings that produced them.
2. **Golden outputs.** Every enhancement method, every darkness level and the mIoU metric are run
   on a fixed synthetic image, and the outputs are stored in `tests/guard/golden_outputs.npz`.
   If someone changes how a method or the metric works, the outputs change and the test fails.

When a change is intended (for example new results from a Colab run), update both files with
`python scripts/update_guardrails.py`, look at what it reports, and commit them together with
the change, so the change is visible in review.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROTECTED_DIRS = ("results", "configs")
GUARD_DIR = REPO / "tests" / "guard"
MANIFEST = GUARD_DIR / "protected_files.json"
GOLDEN = GUARD_DIR / "golden_outputs.npz"
BINARY = {".png", ".jpg", ".jpeg", ".npz", ".pdf", ".zip", ".pkl", ".joblib"}


# ------------------------------------------------------------------ protected files
def file_digest(path: Path) -> str:
    """SHA-256 of a file. Text files are read with Unix line ends, so the fingerprint is the
    same on Windows (CRLF) and on Linux/GitHub (LF) checkouts."""
    data = path.read_bytes()
    if path.suffix.lower() not in BINARY:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def protected_files(repo: Path = REPO) -> list[str]:
    """Committed files under results/ and configs/ (git knows which; ignored files are skipped)."""
    out = subprocess.run(
        ["git", "ls-files", "--", *PROTECTED_DIRS],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(p for p in out.splitlines() if p and (repo / p).is_file())


def current_fingerprints(repo: Path = REPO) -> dict[str, str]:
    return {p: file_digest(repo / p) for p in protected_files(repo)}


def compare_fingerprints(stored: dict[str, str], current: dict[str, str]) -> dict[str, list[str]]:
    """Which protected files were changed, removed or added since the stored fingerprints."""
    return {
        "changed": sorted(p for p in stored.keys() & current.keys() if stored[p] != current[p]),
        "removed": sorted(stored.keys() - current.keys()),
        "added": sorted(current.keys() - stored.keys()),
    }


# ------------------------------------------------------------------ golden outputs
def guard_image() -> np.ndarray:
    """A fixed dark street-like test image: a gradient (sky to road) plus seeded texture."""
    rng = np.random.default_rng(2026)
    h, w = 48, 64
    ramp = np.linspace(10, 70, h, dtype=np.float64)[:, None, None]
    texture = rng.integers(0, 25, (h, w, 3))
    img = ramp + texture
    img[30:40, 10:25] += 90  # a lit object (like a car under a street light)
    return np.clip(img, 0, 255).astype(np.uint8)


def guard_masks() -> tuple[np.ndarray, np.ndarray]:
    """A fixed prediction and ground truth (19 classes, some pixels ignored)."""
    rng = np.random.default_rng(7)
    gt = rng.integers(0, 19, (32, 32)).astype(np.uint8)
    gt[:4] = 255  # ignored pixels
    pred = gt.copy()
    wrong = rng.random((32, 32)) < 0.3
    pred[wrong] = rng.integers(0, 19, int(wrong.sum())).astype(np.uint8)
    return pred, gt


def golden_outputs() -> dict[str, np.ndarray]:
    """Run the core of the project on the fixed inputs (uses the tuned settings from E3)."""
    from lowlight.darken import darken
    from lowlight.enhance import available_methods, enhance
    from lowlight.metrics import image_scores

    params = json.loads((REPO / "results" / "e3_param_sweep" / "best_params.json").read_text())
    params = params["params"]
    img = guard_image()
    out = {}
    for method in available_methods():
        out[f"enhance/{method}"] = enhance(img, method, **params.get(method, {}))
    bright = enhance(img, "gamma", gamma=0.4)  # darken needs a day-like image to start from
    for level in ("L1", "L2", "L3", "L4"):
        out[f"darken/{level}"] = darken(bright, level, seed=42, image_id="guard")
        out[f"darken/{level}_no_noise"] = darken(
            bright, level, seed=42, image_id="guard", noise=False
        )
    pred, gt = guard_masks()
    _, scores = image_scores(pred, gt)
    out["metrics/miou"] = np.array(scores["miou"], dtype=np.float64)
    return out


def compare_golden(
    stored: dict[str, np.ndarray], current: dict[str, np.ndarray]
) -> dict[str, list[str]]:
    """Images may differ by 1 grey level (rounding on another computer); numbers by 1e-9."""
    changed = []
    for key in stored.keys() & current.keys():
        a, b = stored[key], current[key]
        if a.shape != b.shape:
            changed.append(key)
        elif a.dtype == np.uint8:
            if np.abs(a.astype(np.int16) - b.astype(np.int16)).max(initial=0) > 1:
                changed.append(key)
        elif not np.allclose(a, b, rtol=0, atol=1e-9):
            changed.append(key)
    return {
        "changed": sorted(changed),
        "removed": sorted(stored.keys() - current.keys()),
        "added": sorted(current.keys() - stored.keys()),
    }


def load_golden(path: Path = GOLDEN) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def write_all() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Store fresh fingerprints and golden outputs; return what differs from the old ones."""
    GUARD_DIR.mkdir(parents=True, exist_ok=True)
    fp_now, gold_now = current_fingerprints(), golden_outputs()
    old_fp = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {}
    old_gold = load_golden() if GOLDEN.is_file() else {}
    MANIFEST.write_text(json.dumps(fp_now, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(GOLDEN, **gold_now)
    return compare_fingerprints(old_fp, fp_now), compare_golden(old_gold, gold_now)

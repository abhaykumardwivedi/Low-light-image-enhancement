"""Generate the Colab notebooks in notebooks/ from the cell texts below.

The .ipynb files are JSON and hard to review or edit by hand, so the source of truth is this
script. After changing it, run:  python scripts/build_notebooks.py
"""

import json
import re
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"

cells = []


def md(text):
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


md(r"""
# Data setup on Google Colab (run once)

This notebook puts the datasets into **your private Google Drive**, ready for every later experiment.
Nothing is stored on your laptop. It:

1. unpacks the project code from Drive,
2. downloads **NightCity** (real night street images, **no account needed**),
3. downloads **Cityscapes** with your own account and keeps only the 500 val images + labels,
4. downloads **ACDC** with your own account and keeps only the night train/val images + labels,
5. (optional) does the same for **Dark Zurich** val,
6. saves small zips to `My Drive/lowlight-seg/data/` and runs `check-data` on everything.

**This notebook does not need a GPU.** Use *Runtime → Change runtime type → CPU* to save your free GPU time.
Every step can be re-run safely: finished steps are skipped.

## Before you start (one time, about 5 minutes)
NightCity needs nothing from you: you can press *Run all* right away. The ACDC and Cityscapes steps are
skipped (with a message) until you have accounts.

1. When you have them: make sure your ACDC and Cityscapes accounts are active, and that you accepted the ACDC licence once on
   its website (log in, open **Download**, click a package, accept).
2. In this Colab notebook, click the **key icon** (Secrets) in the left sidebar and add four secrets,
   each with *Notebook access* turned on:
   `ACDC_USERNAME`, `ACDC_PASSWORD`, `CITYSCAPES_USERNAME`, `CITYSCAPES_PASSWORD`.
   Never type a password into a cell. Colab remembers these secrets for your Google account.
3. The project code is downloaded automatically from the public GitHub repository. (Alternative: put the zip
   made by `scripts/pack_code.ps1` at `My Drive/lowlight-seg/code/lowlight-code.zip`; it is then used instead.)

Run the cells from top to bottom (*Runtime → Run all* also works).
""")

md("## 1. Connect Google Drive")
code(r"""
from google.colab import drive

drive.mount("/content/drive")

from pathlib import Path

DRIVE = Path("/content/drive/MyDrive/lowlight-seg")  # your private project folder
CODE_ZIP = DRIVE / "code" / "lowlight-code.zip"
DATA_DRIVE = DRIVE / "data"            # prepared dataset zips live here
RAW_DRIVE = DATA_DRIVE / "raw"         # browser-downloaded original zips go here
RESULTS_DRIVE = DRIVE / "results"
REPO = Path("/content/lowlight-seg")   # the code is unpacked here (fast local disk)

for folder in (DATA_DRIVE, RAW_DRIVE, RESULTS_DRIVE):
    folder.mkdir(parents=True, exist_ok=True)

REPO_URL = "https://github.com/abhaykumardwivedi/Low-light-image-enhancement.git"  # public repo
print("Drive connected:", DRIVE)
""")

md("## 2. Unpack the code and record the environment")
code(r"""
import json, platform, shutil, subprocess, sys, zipfile

if REPO.exists():
    shutil.rmtree(REPO)
if CODE_ZIP.is_file():
    # Option 1: the code zip made by scripts/pack_code.ps1 and placed on Drive.
    REPO.mkdir(parents=True)
    with zipfile.ZipFile(CODE_ZIP) as zf:
        zf.extractall(REPO)
        COMMIT = zf.comment.decode() or "unknown"  # git archive stores the commit id here
    print("Code taken from", CODE_ZIP)
else:
    # Option 2: no zip on Drive -> download the code straight from the public GitHub repository.
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
    COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                            text=True).stdout.strip()
    print("Code taken from", REPO_URL)

# Install the project package (dependencies used here are already preinstalled on Colab).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "--no-deps"], check=True)
sys.path.insert(0, str(REPO / "src"))  # make `import lowlight` work in this running notebook too

import logging
import cv2, numpy, yaml
import lowlight.data_prep as dp

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

env = {
    "code_commit": COMMIT,
    "python": platform.python_version(),
    "numpy": numpy.__version__,
    "opencv": cv2.__version__,
    "pyyaml": yaml.__version__,
}
(RESULTS_DRIVE / "colab_env_data_setup.json").write_text(json.dumps(env, indent=2))
print(json.dumps(env, indent=2))
""")


md(r"""
## 3. NightCity (no account needed)

Downloads NightCity from its public Google Drive links: the corrected **NightCity-fine** labels (Wei et al.,
ICCV 2023), plus the original images if the labels zip does not already contain them. Everything is unpacked
into `data/nightcity`, a short summary of the folder layout is printed (and saved to
`results/nightcity_layout.txt`), and `nightcity.zip` is saved to Drive.
""")
code(r"""
from lowlight.datasets import find_nightcity

NC_ZIP = DATA_DRIVE / "nightcity.zip"
nc_root = REPO / "data" / "nightcity"


def nightcity_count():
    try:
        return len(find_nightcity(nc_root, "train")) + len(find_nightcity(nc_root, "val"))
    except Exception:
        return 0


if NC_ZIP.is_file():
    print("nightcity.zip is already on Drive - skipping.")
else:
    raw = Path("/content/raw_nightcity")
    manual = sorted(RAW_DRIVE.glob("*ight*ity*.zip"))  # fallback: zips you uploaded by hand
    try:
        fine = dp.download_gdrive(dp.NIGHTCITY_FILES["nightcity_fine.zip"], raw / "nightcity_fine.zip")
        dp.unzip_to(fine, nc_root / "fine")
        if nightcity_count() < 1000:  # the fine zip holds only labels: fetch the images too
            imgs = dp.download_gdrive(dp.NIGHTCITY_FILES["nightcity_images.zip"], raw / "nightcity_images.zip")
            dp.unzip_to(imgs, nc_root / "images")
    except RuntimeError as e:
        if not manual:
            raise
        print(f"Automatic download failed ({e}); using the zips in data/raw instead.")
        for z in manual:
            dp.unzip_to(z, nc_root / z.stem)
    layout = dp.tree_summary(nc_root)
    print(layout)
    (RESULTS_DRIVE / "nightcity_layout.txt").write_text(layout)
    print(f"Found {nightcity_count()} NightCity images with the expected folder names.")
    local_zip = Path("/content/nightcity.zip")
    dp.make_zip(nc_root, local_zip)
    shutil.copy(local_zip, NC_ZIP)
    shutil.rmtree(raw, ignore_errors=True)
    print("Saved", NC_ZIP, f"({NC_ZIP.stat().st_size / 1e9:.2f} GB)")
""")

md(r"""
## 4. Cityscapes val (download inside Colab)

Downloads about **11.5 GB** from the official website onto Colab's temporary disk (often 10–30 minutes),
keeps only the 500 val images and their labels (~1–1.5 GB), and saves `cityscapes_val.zip` to Drive.
The big zip never reaches your laptop or your Drive. If your account is not approved yet, this cell
just prints a message and skips; run it again later.
""")
code(r"""
CS_ZIP = DATA_DRIVE / "cityscapes_val.zip"

if CS_ZIP.is_file():
    print("cityscapes_val.zip is already on Drive - skipping.")
else:
    from google.colab import userdata
    try:
        cs_user = userdata.get("CITYSCAPES_USERNAME")
        cs_pass = userdata.get("CITYSCAPES_PASSWORD")
    except Exception as e:  # secret missing or notebook access not granted
        cs_user = cs_pass = None
        print("Skipping Cityscapes: add CITYSCAPES_USERNAME and CITYSCAPES_PASSWORD in Colab Secrets",
              f"(key icon) with 'Notebook access' on. Details: {e}")
    if cs_user and cs_pass:
        raw = Path("/content/raw_cityscapes")
        zips = dp.download_cityscapes(
            cs_user, cs_pass, ["gtFine_trainvaltest.zip", "leftImg8bit_trainvaltest.zip"], raw
        )
        n = dp.extract_matching(zips, REPO / "data" / "cityscapes", dp.CITYSCAPES_VAL_PATTERNS)
        print(f"Kept {n} files (expected 1000 = 500 images + 500 labels).")
        local_zip = Path("/content/cityscapes_val.zip")
        dp.make_zip(REPO / "data" / "cityscapes", local_zip)
        shutil.copy(local_zip, CS_ZIP)
        shutil.rmtree(raw)  # free Colab disk space
        print("Saved", CS_ZIP, f"({CS_ZIP.stat().st_size / 1e9:.2f} GB)")
""")

md(r"""
## 5. ACDC night (download inside Colab)

Logs in to ACDC with your secrets, downloads the images and labels zips onto Colab's temporary disk, keeps only
the **night** train and val images with their `*_gt_labelTrainIds.png` labels, and saves `acdc_night.zip` to Drive.
If the automatic download does not work, upload the ACDC zips to `My Drive/lowlight-seg/data/raw/` by hand and
run this cell again; it then uses those instead.
""")
code(r"""
ACDC_ZIP = DATA_DRIVE / "acdc_night.zip"


def copy_raw_to_local(zips, folder):
    # Reading a big zip directly from Drive is slow, so copy it to Colab's local disk first.
    folder.mkdir(parents=True, exist_ok=True)
    local = []
    for z in zips:
        dst = folder / z.name
        if not (dst.is_file() and dst.stat().st_size == z.stat().st_size):
            print("Copying", z.name, f"({z.stat().st_size / 1e9:.2f} GB) to local disk...")
            shutil.copy(z, dst)
        local.append(dst)
    return local


from google.colab import userdata

if ACDC_ZIP.is_file():
    print("acdc_night.zip is already on Drive - skipping.")
else:
    local = []
    try:
        acdc_user = userdata.get("ACDC_USERNAME")
        acdc_pass = userdata.get("ACDC_PASSWORD")
    except Exception as e:
        acdc_user = acdc_pass = None
        print(f"No ACDC secrets ({e}); looking for uploaded zips in {RAW_DRIVE} instead.")
    if acdc_user and acdc_pass:
        local = dp.download_acdc(acdc_user, acdc_pass, Path("/content/raw_acdc"))
    else:
        acdc_raw = [z for z in sorted(RAW_DRIVE.glob("*.zip")) if not any(w in z.name.lower() for w in ("zurich", "nightcity"))]
        if acdc_raw:
            print("Using:", [z.name for z in acdc_raw])
            local = copy_raw_to_local(acdc_raw, Path("/content/raw_acdc"))
    if not local:
        print("ACDC skipped: add the ACDC secrets (or upload the zips) and run this cell again.")
    else:
        n = dp.extract_matching(local, REPO / "data" / "acdc", dp.ACDC_NIGHT_PATTERNS)
        print(f"Kept {n} files (expected 1012 = 506 images + 506 labels).")
        if n == 0:
            raise RuntimeError("No ACDC night files found inside these zips. Compare the zip contents "
                               "below with ACDC_NIGHT_PATTERNS in data_prep.py:\n" +
                               str(zipfile.ZipFile(local[0]).namelist()[:20]))
        local_zip = Path("/content/acdc_night.zip")
        dp.make_zip(REPO / "data" / "acdc", local_zip)
        shutil.copy(local_zip, ACDC_ZIP)
        shutil.rmtree("/content/raw_acdc")
        print("Saved", ACDC_ZIP, f"({ACDC_ZIP.stat().st_size / 1e9:.2f} GB)")
""")

DARKZURICH_MD = r"""
## 6. Dark Zurich val (second real-night dataset, for E7)

Downloads Dark Zurich val (about 215 MB) straight from ETH Zurich: no account needed. Keeps only the 50
labelled night images and their labels and saves `darkzurich_val.zip` to Drive. (A Dark Zurich zip you
put in `data/raw/` yourself is used instead, if there is one.)
"""
DARKZURICH_CODE = r"""
DZ_ZIP = DATA_DRIVE / "darkzurich_val.zip"

if DZ_ZIP.is_file():
    print("darkzurich_val.zip is already on Drive - skipping.")
else:
    raw = Path("/content/raw_dz")
    raw.mkdir(parents=True, exist_ok=True)
    local = []
    for z in sorted(RAW_DRIVE.glob("*.zip")):
        if "zurich" in z.name.lower():
            shutil.copy(z, raw / z.name)
            local.append(raw / z.name)
    if not local:
        print("Downloading Dark Zurich val (about 215 MB)...")
        local = [dp.download_http(dp.DARKZURICH_VAL_URL, raw / "Dark_Zurich_val_anon.zip")]
    n = dp.extract_matching(local, REPO / "data" / "darkzurich", dp.DARKZURICH_VAL_PATTERNS)
    print(f"Kept {n} files (expected 100 = 50 images + 50 labels).")
    if n == 0:
        raise RuntimeError("No Dark Zurich val files found in the zip.")
    local_zip = Path("/content/darkzurich_val.zip")
    dp.make_zip(REPO / "data" / "darkzurich", local_zip)
    shutil.copy(local_zip, DZ_ZIP)
    shutil.rmtree(raw, ignore_errors=True)
    print("Saved", DZ_ZIP)
"""
KITTI_MD = r"""
## 6b. KITTI semantics (daytime street scenes, for E2 when Cityscapes is not available)

Downloads the KITTI semantic segmentation benchmark (about 330 MB) straight from its public server: no
account needed. Its 200 labelled images are daytime street scenes labelled with the Cityscapes classes,
so they can be darkened step by step for E2 (decision D59). Saves `kitti.zip` to Drive.
"""
KITTI_CODE = r"""
KITTI_ZIP = DATA_DRIVE / "kitti.zip"

if KITTI_ZIP.is_file():
    print("kitti.zip is already on Drive - skipping.")
else:
    raw = Path("/content/raw_kitti")
    print("Downloading KITTI semantics (about 330 MB)...")
    local = [dp.download_http(dp.KITTI_SEMANTICS_URL, raw / "data_semantics.zip")]
    n = dp.extract_matching(local, REPO / "data" / "kitti", dp.KITTI_PATTERNS)
    print(f"Kept {n} files (expected 400 = 200 images + 200 labels).")
    if n == 0:
        raise RuntimeError("No KITTI files found in the zip.")
    local_zip = Path("/content/kitti.zip")
    dp.make_zip(REPO / "data" / "kitti", local_zip)
    shutil.copy(local_zip, KITTI_ZIP)
    shutil.rmtree(raw, ignore_errors=True)
    print("Saved", KITTI_ZIP)
"""
md(DARKZURICH_MD)
code(DARKZURICH_CODE)
md(KITTI_MD)
code(KITTI_CODE)

md(r"""
## 7. Check all data

Unpacks the prepared zips (if this is a fresh session) and runs `check-data --deep`, which opens every
image and label. The report is also saved to `My Drive/lowlight-seg/results/data_check.json`.
**Save the printed table** (copy it into `docs/PROGRESS.md`) for the M1 checkpoint.
""")
code(r"""
for z in (DATA_DRIVE / "nightcity.zip", DATA_DRIVE / "acdc_night.zip", DATA_DRIVE / "cityscapes_val.zip",
          DATA_DRIVE / "darkzurich_val.zip", DATA_DRIVE / "kitti.zip"):
    marker = REPO / "data" / f".{z.stem}_unpacked"
    if z.is_file() and not marker.exists():
        print("Unpacking", z.name)
        dp.unzip_to(z, REPO / "data")
        marker.touch()

result = subprocess.run(
    [sys.executable, "-m", "lowlight.cli", "check-data", "--deep",
     "--json", str(RESULTS_DRIVE / "data_check.json")],
    cwd=REPO, capture_output=True, text=True,
)
print(result.stdout)
print(result.stderr)
print("Code commit:", COMMIT)
""")

md(r"""
## 8. (Optional) Free Drive space

After check-data says **ALL REQUIRED DATA OK**, the original ACDC/Dark Zurich zips in `data/raw/` are no
longer needed. Set `DELETE_RAW = True` and run this cell to delete them.
""")
code(r"""
DELETE_RAW = False  # change to True only after the data check passed

if DELETE_RAW:
    for z in sorted(RAW_DRIVE.glob("*.zip")):
        print("Deleting", z.name)
        z.unlink()
else:
    print("Nothing deleted. Raw zips:", [z.name for z in RAW_DRIVE.glob("*.zip")])
""")


def renumber(cell_list):
    """Number the "## N. title" headings 1, 2, 3, ... in order (parts come from several places)."""
    number = 0
    for cell in cell_list:
        if (
            cell["cell_type"] == "markdown"
            and cell["source"]
            and re.match(r"## \d+b?\.", cell["source"][0])
        ):
            number += 1
            cell["source"] = [
                re.sub(r"^## \d+b?\.", f"## {number}.", cell["source"][0]),
                *cell["source"][1:],
            ]


def save(filename):
    """Write the collected cells as a notebook and start a new, empty cell list."""
    renumber(cells)
    nb = {
        "cells": list(cells),
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    path = NOTEBOOK_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", path, len(cells), "cells")
    SAVED[filename] = [dict(c) for c in cells]
    cells.clear()


SAVED: dict[
    str, list
] = {}  # cells of every notebook written so far (re-used by the all-in-one notebook)


# The "connect Drive" and "unpack code" cells (with their headings) are shared by every notebook.
SETUP_CELLS = [dict(c) for c in cells[1:5]]
save("colab_data_setup.ipynb")


# =============================================================================================
# notebooks/colab_model_check.ipynb (M3)
# =============================================================================================

md(r"""
# Model check on Google Colab (M3)

Checks that the segmentation models work correctly before any experiment is run:

1. installs the pinned model library (`transformers`),
2. runs **all** tests, including the slow ones that download and run the real models,
3. scores SegFormer-B0, SegFormer-B2 and Mask2Former on **50 NightCity val images** and saves example
   pictures (none / gamma / CLAHE / gamma+CLAHE),
4. if Cityscapes is available: the **sanity check** - SegFormer-B0 on all 500 clean Cityscapes val images at
   short side 512 and 1024 (should be about 65% mIoU or more),
5. copies everything to `My Drive/lowlight-seg/results/m3_check/`.

**Use a GPU:** *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*. It takes about 10-20 minutes.
Run `colab_data_setup.ipynb` first (once). When it finishes, **save the printed output of steps 4-6**
(copy it into `docs/PROGRESS.md`) for the M3 checkpoint.
""")
cells.extend(dict(c) for c in SETUP_CELLS)

md("## 3. Install the pinned model library")
code(r"""
TRANSFORMERS_VERSION = "5.23.0"  # the version pinned in requirements.txt
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS_VERSION}"],
                   capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
check = subprocess.run([sys.executable, "-c", "import torch, transformers; "
                        "print('torch', torch.__version__, '| transformers', transformers.__version__, "
                        "'| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"],
                       capture_output=True, text=True)
print(check.stdout, check.stderr[-2000:])
if "GPU: NONE" in check.stdout:
    print("WARNING: no GPU. Use Runtime -> Change runtime type -> T4 GPU, then run all again.")
""")

md("## 4. Unpack the prepared data")
code(r"""
for z in sorted(DATA_DRIVE.glob("*.zip")):
    marker = REPO / "data" / f".{z.stem}_unpacked"
    already_there = (REPO / "data" / z.stem.split("_")[0]).is_dir()  # e.g. just downloaded above
    if not marker.exists() and not already_there:
        print("Unpacking", z.name)
        dp.unzip_to(z, REPO / "data")
        marker.touch()
print(subprocess.run([sys.executable, "-m", "lowlight.cli", "check-data"], cwd=REPO,
                     capture_output=True, text=True).stdout)
""")

md(r"""
## 5. Run every test, including the slow model tests
""")
code(r"""
r = subprocess.run([sys.executable, "-m", "pytest", "-m", "slow or not slow", "-q", "-rs", "-p", "no:cacheprovider"],
                   cwd=REPO, capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-3000:])
""")

md(r"""
## 6. Score the three models on NightCity val (50 images) and save example pictures
""")
code(r"""
def run(args):
    r = subprocess.run([sys.executable, "scripts/model_check.py", *args], cwd=REPO, capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-4000:])

if (REPO / "data" / "nightcity").is_dir():
    run(["--dataset", "nightcity", "--split", "val", "--limit", "50"])
else:
    print("NightCity is not unpacked: run colab_data_setup.ipynb first.")
""")

md(r"""
## 7. Sanity check on clean Cityscapes val (only if Cityscapes was downloaded)
""")
code(r"""
if (REPO / "data" / "cityscapes").is_dir():
    run(["--dataset", "cityscapes", "--split", "val", "--models", "segformer_b0",
         "--short-side", "512", "1024", "--grids", "2"])
else:
    print("Cityscapes not available yet - sanity check skipped (it runs once you have the account).")
""")

KITTI_CHECK_MD = r"""
## 7b. Daytime reference on KITTI (200 images, no account needed)

Scores the three models on clean daytime KITTI images, to compare with their night scores.
"""
KITTI_CHECK_CODE = r"""
def run_check(args):
    r = subprocess.run([sys.executable, "scripts/model_check.py", *args], cwd=REPO, capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-4000:])

local_m3 = REPO / "results" / "m3_check"
if (RESULTS_DRIVE / "m3_check").is_dir() and not (local_m3 / "summary.csv").is_file():
    shutil.copytree(RESULTS_DRIVE / "m3_check", local_m3, dirs_exist_ok=True)  # keep earlier rows
if (REPO / "data" / "kitti").is_dir():
    run_check(["--dataset", "kitti", "--split", "val", "--grids", "2"])
    shutil.copytree(local_m3, RESULTS_DRIVE / "m3_check", dirs_exist_ok=True)
else:
    print("KITTI is not unpacked - daytime reference skipped.")
"""
md(KITTI_CHECK_MD)
code(KITTI_CHECK_CODE)

md("## 8. Copy the results to Drive")
code(r"""
src = REPO / "results" / "m3_check"
if src.is_dir():
    shutil.copytree(src, RESULTS_DRIVE / "m3_check", dirs_exist_ok=True)
    print("Copied to", RESULTS_DRIVE / "m3_check")
    print((src / "summary.csv").read_text())
""")
save("colab_model_check.ipynb")


# =============================================================================================
# notebooks/colab_run.ipynb (M4-M5): every experiment
# =============================================================================================

MODEL_SETUP = r"""
TRANSFORMERS_VERSION = "5.23.0"  # the version pinned in requirements.txt
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS_VERSION}",
                    "scikit-learn", "scipy", "matplotlib", "tqdm", "joblib"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
check = subprocess.run([sys.executable, "-c", "import torch, transformers; "
                        "print('torch', torch.__version__, '| transformers', transformers.__version__, "
                        "'| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"],
                       capture_output=True, text=True)
print(check.stdout, check.stderr[-2000:])
if "GPU: NONE" in check.stdout:
    print("WARNING: no GPU. Use Runtime -> Change runtime type -> T4 GPU, then run all again.")
"""

UNPACK_DATA = r"""
for z in sorted(DATA_DRIVE.glob("*.zip")):
    marker = REPO / "data" / f".{z.stem}_unpacked"
    already_there = (REPO / "data" / z.stem.split("_")[0]).is_dir()  # e.g. just downloaded above
    if not marker.exists() and not already_there:
        print("Unpacking", z.name)
        dp.unzip_to(z, REPO / "data")
        marker.touch()
print(subprocess.run([sys.executable, "-m", "lowlight.cli", "check-data"], cwd=REPO,
                     capture_output=True, text=True).stdout)
"""

md(r"""
# Run every experiment on Google Colab (E3 -> E1 -> E2 -> E4 -> E5 -> E6 -> E7)

Runs the full experiments with the free Colab GPU and writes every result **directly to your Drive**
(`My Drive/lowlight-seg/results/`). If Colab disconnects, just run all cells again: finished parts are
skipped (the runner is resumable), so nothing is lost.

**Use a GPU:** *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*.
Run `colab_data_setup.ipynb` first (once). Rough times on a T4: E3 about 1 hour, E1 about 30 minutes,
E2 about 2-3 hours, E5 about 15 minutes, E6 about 1 hour. Free Colab sessions last a few hours, so the
whole list may need two or three sessions: simply press *Run all* again.

At the end, download `results_for_laptop.zip` from `My Drive/lowlight-seg/` and unzip it into the
project's `results/` folder on the laptop, then run `python -m lowlight.cli report-assets` there.
""")
cells.extend(dict(c) for c in SETUP_CELLS)
md("## 3. Install the model libraries")
code(MODEL_SETUP)
md("## 4. Unpack the prepared data")
code(UNPACK_DATA)

md(r"""
## 5. Settings

* `NIGHT`: the real-night dataset. ACDC night is the main one; if it is not available yet, NightCity is used.
* `SHORT_SIDE`: inference size. 512 is the CPU default and the size of the sanity check; keep it the same
  for every experiment so all numbers are comparable.
* `TRIAL`: `True` = quick 20-image test run; results go to `*_dev` folders and are NOT used in the report.
  Set it to `False` for the real results.
* `LIMIT`: images per split for the real results. `None` = every image. A number (e.g. `300`) uses a fixed,
  seeded subset to finish faster; the image count is saved with the results and printed in every report table.
""")
code(r"""
NIGHT = "acdc_night" if (REPO / "data" / "acdc").is_dir() else "nightcity"
HAVE_CITYSCAPES = (REPO / "data" / "cityscapes").is_dir()
HAVE_DARKZURICH = (REPO / "data" / "darkzurich").is_dir()
HAVE_KITTI = (REPO / "data" / "kitti").is_dir()
DAY = "cityscapes" if HAVE_CITYSCAPES else ("kitti" if HAVE_KITTI else None)  # daytime set for E2 (D59)
SHORT_SIDE = 512
TRIAL = True   # True = quick 20-image test; False = real results
LIMIT = None   # real results: None = all images, or e.g. 300 for a faster run on a fixed subset
if TRIAL:
    LIMIT = 20
SUFFIX = "_dev" if TRIAL else ""

def run_exp(config, name, extra=()):
    args = [sys.executable, "-m", "lowlight.cli", "run", "--config", f"configs/experiments/{config}.yaml",
            "--results-root", str(RESULTS_DRIVE), "--short-side", str(SHORT_SIDE),
            "--experiment", name + SUFFIX, "--analyse", *extra]
    if LIMIT is not None:
        args += ["--limit", str(LIMIT)]
    print("Running", name, "...")
    r = subprocess.run(args, cwd=REPO, capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-4000:])
    if r.returncode != 0:
        raise RuntimeError(f"{name} failed (see the messages above). Fix it, then run this cell again.")

print("Night dataset:", NIGHT, "| Daytime set for E2:", DAY, "| Dark Zurich:", HAVE_DARKZURICH)
print("Trial run:" if TRIAL else "Real run:", "all images" if LIMIT is None else f"{LIMIT} images per split")
""")

md(r"""
## 6. E3: parameter sweep on the night TRAIN split (picks the parameters for everything else)
""")
code(r"""
run_exp("e3_param_sweep", "e3_param_sweep", ["--dataset", NIGHT])
""")

md("## 7. E1: real-night baseline on the night VAL split (three models)")
code(r"""
run_exp("e1_real_night", "e1_real_night", ["--dataset", NIGHT])
""")

CALIBRATE_MD = r"""
## 8. Calibrate the darkness levels (L3/L4 bracket real night brightness)

Darkens daytime images until levels L3 and L4 have about the same mean lightness as real night images
(night TRAIN split only). Rewrites `configs/darkness_levels.yaml` for E2 and saves the figure and a copy
of the levels in `results/calibration/`.
"""
CALIBRATE_CODE = r"""
if DAY:
    r = subprocess.run([sys.executable, "scripts/calibrate_darkness.py", "--night", NIGHT, "--day", DAY, "--write"],
                       cwd=REPO, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode != 0:
        raise RuntimeError("Calibration failed (see the messages above).")
    shutil.copytree(REPO / "results" / "calibration", RESULTS_DRIVE / "calibration", dirs_exist_ok=True)
else:
    print("No daytime dataset - calibration skipped.")
"""
E2_MD = "## 9. E2: controlled darkness (Cityscapes val, or KITTI if Cityscapes is not available)"
E2_CODE = r"""
if DAY:
    run_exp("e2_controlled_darkness", "e2_controlled_darkness", ["--dataset", DAY])
else:
    print("No daytime dataset - E2 skipped.")
"""
md(CALIBRATE_MD)
code(CALIBRATE_CODE)
md(E2_MD)
code(E2_CODE)

md("## 9. E4: class-wise analysis (no model, re-uses E1 and E2)")
code(r"""
run_exp("e4_classwise", "e4_classwise")
""")

md("## 10. E5: speed (GPU runtime now; run this cell again on a CPU runtime for the CPU column)")
code(r"""
import torch
device_tag = "gpu" if torch.cuda.is_available() else "cpu"
run_exp("e5_speed", f"e5_speed_{device_tag}" if device_tag == "cpu" else "e5_speed", ["--dataset", NIGHT])
""")

md("## 11. E6: adaptive selector (trained on night train, compared on night val)")
code(r"""
run_exp("e6_selector", "e6_selector", ["--dataset", NIGHT])
sel = REPO / "weights" / "selector.joblib"
if sel.is_file():
    (DRIVE / "weights").mkdir(exist_ok=True)
    shutil.copy2(sel, DRIVE / "weights" / "selector.joblib")
    print("Selector saved to", DRIVE / "weights" / "selector.joblib")
""")

md("## 12. E7 (stretch): cross-dataset check on Dark Zurich val")
code(r"""
if HAVE_DARKZURICH:
    run_exp("e7_cross_dataset", "e7_cross_dataset")
else:
    print("Dark Zurich not available - E7 skipped (it is a stretch goal).")
""")

md(r"""
## 13. Report assets and the zip for the laptop

Builds every final table and figure into `results/report_assets/` on Drive, then packs the results
(without the large confusion-matrix files) into `My Drive/lowlight-seg/results_for_laptop.zip`.
""")
code(r"""
r = subprocess.run([sys.executable, "-m", "lowlight.cli", "report-assets", "--results-root", str(RESULTS_DRIVE),
                    "--no-readme"], cwd=REPO, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])

out_zip = DRIVE / "results_for_laptop.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in RESULTS_DRIVE.rglob("*"):
        rel = f.relative_to(RESULTS_DRIVE)
        if f.is_file() and not {"cm", "conditions", "parts"} & set(rel.parts):
            z.write(f, rel.as_posix())
print("Download", out_zip, "and unzip it into the project's results/ folder.")
print((RESULTS_DRIVE / "report_assets" / "RESULTS.md").read_text()[:4000])
""")
save("colab_run.ipynb")


# =============================================================================================
# notebooks/colab_demo.ipynb (M6): the Streamlit demo with the real models
# =============================================================================================

md(r"""
# Streamlit demo on Google Colab (real models, free)

Starts the web demo with the real SegFormer / Mask2Former models on Colab and gives you a public link
that works for as long as this notebook runs. It uses a free Cloudflare "quick tunnel" (no account).

A CPU runtime is enough for SegFormer-B0 (a few seconds per image); a GPU makes B2 and Mask2Former faster.
Stop the demo with *Runtime -> Interrupt execution* (the link stops working).
""")
cells.extend(dict(c) for c in SETUP_CELLS)
md("## 3. Install the model libraries and Streamlit")
code(
    MODEL_SETUP
    + r"""
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "streamlit==1.67.0"], capture_output=True, text=True)
print(r.stderr[-1500:])
"""
)
md("## 4. Sample images and the trained selector")
code(
    UNPACK_DATA
    + r"""
for name in ("acdc_night", "nightcity"):
    if (REPO / "data" / name.split("_")[0]).is_dir():
        print(subprocess.run([sys.executable, "scripts/copy_samples.py", "--dataset", name, "--split", "val", "--n", "6"],
                             cwd=REPO, capture_output=True, text=True).stdout[-1500:])
        break
sel = DRIVE / "weights" / "selector.joblib"
if sel.is_file():
    (REPO / "weights").mkdir(exist_ok=True)
    shutil.copy2(sel, REPO / "weights" / "selector.joblib")
    print("Using the trained selector from E6.")
else:
    print("No trained selector yet: auto-select uses the rule-based selector.")
"""
)
md("## 5. Start the demo and print the public link")
code(r"""
import re, time, urllib.request

if not Path("/content/cloudflared").exists():
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "/content/cloudflared")
    Path("/content/cloudflared").chmod(0o755)

app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", "8501",
                        "--server.headless", "true"], cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
tunnel = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", "http://localhost:8501"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in tunnel.stdout:
    found = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if found:
        print("Open the demo here:", found.group(0))
        break
while app.poll() is None:  # keep the cell running while the demo is in use
    time.sleep(5)
""")
save("colab_demo.ipynb")


# =============================================================================================
# notebooks/colab_everything.ipynb: the whole project in ONE "Run all"
# =============================================================================================

md(r"""
# The whole project on Google Colab in one go

One *Run all* does everything, in this order, with nothing on your laptop:

1. gets the code (from the public GitHub repository),
2. downloads the datasets into your Google Drive (NightCity needs no account; ACDC and Cityscapes are used
   automatically once their logins are in Colab Secrets - see `colab_data_setup` for the details),
3. checks the data and the models (all tests, including the slow model tests, and the sanity check),
4. runs every experiment E3 -> E1 -> E2 -> E4 -> E5 -> E6 -> E7, writing results straight to Drive,
5. builds every final table and figure into `My Drive/lowlight-seg/results/report_assets/`.

**Use a GPU:** *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*.
A free session lasts a few hours. If it stops, open the notebook again and press *Run all*: finished downloads
and finished experiment parts are skipped, so it continues where it stopped.
""")
data_part = SAVED["colab_data_setup.ipynb"][5:]
check_part = SAVED["colab_model_check.ipynb"][9:]
run_install = SAVED["colab_run.ipynb"][5:9]
run_part = SAVED["colab_run.ipynb"][9:]
cells.extend(dict(c) for c in SETUP_CELLS + data_part + run_install + check_part + run_part)

# Renumber the "## N. title" headings, because the parts come from different notebooks.
number = 0
for cell in cells:
    if (
        cell["cell_type"] == "markdown"
        and cell["source"]
        and re.match(r"## \d+\.", cell["source"][0])
    ):
        number += 1
        cell["source"] = [
            re.sub(r"^## \d+\.", f"## {number}.", cell["source"][0]),
            *cell["source"][1:],
        ]
save("colab_everything.ipynb")


# =============================================================================================
# notebooks/colab_finish.ipynb: only the parts that need KITTI and Dark Zurich (decision D59)
# =============================================================================================


def cells_under(notebook, heading):
    """The markdown cell whose first line contains `heading`, plus the code cell after it."""
    nb = SAVED[notebook]
    for i, cell in enumerate(nb):
        if cell["cell_type"] == "markdown" and heading in cell["source"][0]:
            return [dict(nb[i]), dict(nb[i + 1])]
    raise KeyError(heading)


md(r"""
# Finish the project: E2 (controlled darkness), E7 (Dark Zurich) and the daytime reference

Use this after `colab_everything.ipynb` has produced E1, E3, E5 and E6. It needs **no dataset account**:

1. downloads Dark Zurich val and KITTI semantics (free direct links) into your Drive,
2. scores the models on clean daytime KITTI images,
3. calibrates the darkness levels, runs E2 on KITTI and E7 on Dark Zurich, and re-runs E4,
4. rebuilds every table and figure and packs `results_for_laptop.zip`.

**Use a GPU:** *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*. If it stops, press
*Run all* again: finished parts are skipped.
""")
cells.extend(dict(c) for c in SETUP_CELLS)
md(DARKZURICH_MD)
code(DARKZURICH_CODE)
md(KITTI_MD)
code(KITTI_CODE)
cells.extend(cells_under("colab_run.ipynb", "Install the model libraries"))
cells.extend(cells_under("colab_run.ipynb", "Unpack the prepared data"))
md(KITTI_CHECK_MD)
code(KITTI_CHECK_CODE)
settings = cells_under("colab_run.ipynb", "Settings")
settings[1]["source"] = [
    line.replace("TRIAL = True ", "TRIAL = False").replace("LIMIT = None ", "LIMIT = 300  ")
    for line in settings[1]["source"]
]
cells.extend(settings)
md(CALIBRATE_MD)
code(CALIBRATE_CODE)
md(E2_MD)
code(E2_CODE)
cells.extend(cells_under("colab_run.ipynb", "E4: class-wise"))
cells.extend(cells_under("colab_run.ipynb", "E7 (stretch)"))
cells.extend(cells_under("colab_run.ipynb", "Report assets"))
number = 0
for cell in cells:
    if (
        cell["cell_type"] == "markdown"
        and cell["source"]
        and re.match(r"## \d+b?\.", cell["source"][0])
    ):
        number += 1
        cell["source"] = [
            re.sub(r"^## \d+b?\.", f"## {number}.", cell["source"][0]),
            *cell["source"][1:],
        ]
save("colab_finish.ipynb")

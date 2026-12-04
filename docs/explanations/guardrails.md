# Guardrails: protecting the finished project

**Files:** `src/lowlight/guardrails.py`, `tests/test_guardrails.py`, `tests/guard/`,
`scripts/update_guardrails.py`, `.github/workflows/checks.yml`, `.github/CODEOWNERS`.

## Why we need them

The project is finished and public. Several people can push to the repository, and the website
rebuilds from `main` on every push. One careless commit could:
- edit or delete a result file, so the website and report show numbers we never measured;
- change how a method works (for example CLAHE), so the code no longer matches our results;
- delete or force-push `main`, wiping the history.

The guardrails make such a change **fail loudly** before anyone relies on it.

## The four layers

| Layer | What it stops | Where |
|---|---|---|
| 1. Protected-file fingerprints | Silent edits, deletions or additions in `results/` and `configs/` | `tests/guard/protected_files.json` |
| 2. Golden outputs | A core method (enhancement, darkening, mIoU) behaving differently | `tests/guard/golden_outputs.npz` |
| 3. Automatic checks on GitHub | Broken code reaching `main` unnoticed | `.github/workflows/checks.yml` |
| 4. GitHub rules on `main` | Deleting or force-pushing `main`; unreviewed changes by collaborators | repository settings + `CODEOWNERS` |

### 1. Fingerprints of the protected files

A **fingerprint (SHA-256 hash)** is a 64-character code calculated from a file's bytes. Changing
even one character gives a completely different code. We store the fingerprint of every committed
file in `results/` and `configs/`. The test recalculates them and lists every file that was
**changed, removed or added**.

Example: someone changes `24.1` to `26.1` in `results/e1_real_night/summary.csv`. The test fails
with `Protected files differ: {'changed': ['results/e1_real_night/summary.csv'], ...}`.

Windows saves text with CRLF line ends and Linux with LF. The fingerprint is taken after turning
CRLF into LF, so the same file gives the same code on the laptop and on GitHub.

### 2. Golden outputs

We run every enhancement method (with the tuned E3 settings), every darkness level (with and
without noise) and the mIoU metric on a **fixed synthetic image** and save the outputs. The test
runs them again and compares. Images may differ by at most 1 grey level (rounding can differ
slightly between computers); the mIoU must match to 1e-9.

This is called a **regression test**: it does not prove the method is right (other tests do
that), it proves the method has **not changed** since our results were made.

### 3. Checks on every push and pull request

GitHub Actions (free for public repositories) runs `ruff check`, `ruff format --check` and the
whole test suite, including the guardrails, on a clean Linux machine. A green tick means all is
well; a red cross shows exactly which check failed. It installs the same light packages as the
laptop (no PyTorch), so it takes about 2 minutes.

### 4. Rules on GitHub

Set once in the repository settings (steps in README, "Guardrails"):
- **Restrict deletions** and **Block force pushes** on `main`, for everyone, owner included.
- Collaborators must open a **pull request**; it can be merged only when the checks pass and the
  owner (named in `CODEOWNERS`) approves.

## Making an intended change

New results from Colab, or a deliberate fix to a method:

```powershell
python scripts/update_guardrails.py   # rewrites tests/guard/ and lists every difference
pytest                                # all green again
git add tests/guard  # commit together with the change itself
```

Read the list it prints. If a file appears that you did not mean to change, stop and find out why.

## Viva questions

1. **Why fingerprint the results instead of just trusting Git history?** Git records a change but
   does not stop it. The fingerprint test turns an unintended change into a failing check that
   everyone sees before the website shows the new number.
2. **What is a regression test?** A test that checks behaviour has not changed compared with a
   known-good version. Our golden outputs are regression tests for the core methods.
3. **Why allow a difference of 1 grey level?** Floating-point rounding can differ slightly between
   processors and operating systems; a real change to a method moves many pixels by much more.
4. **Can the owner still break things?** The owner can push directly, but cannot delete or
   force-push `main`, and every push is checked, so a mistake shows up at once and can be
   reverted from history.
5. **Why does the check not install PyTorch?** The laptop tests run without it; the slow model
   tests run on Colab. This keeps the check fast and free.

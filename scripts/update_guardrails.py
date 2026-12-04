"""Update the guardrail files after an INTENDED change to results/, configs/ or a core method.

Usage (from the repo root):   python scripts/update_guardrails.py

It rewrites tests/guard/protected_files.json and tests/guard/golden_outputs.npz and prints
every file and output that changed. Read that list: if something is listed that you did not
mean to change, stop and find out why before committing. See lowlight/guardrails.py.
"""

from lowlight.guardrails import write_all


def show(title: str, diff: dict[str, list[str]]) -> None:
    print(f"\n{title}")
    if not any(diff.values()):
        print("  no changes")
    for kind in ("changed", "removed", "added"):
        for item in diff[kind]:
            print(f"  {kind:8s} {item}")


if __name__ == "__main__":
    files, golden = write_all()
    show("Protected files (results/, configs/):", files)
    show("Golden outputs (enhancement, darkening, metric):", golden)
    print("\nCommit tests/guard/ together with the change.")

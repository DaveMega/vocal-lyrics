#!/usr/bin/env python3
"""Is everything here to run with no internet?  Lists every model (present / missing, size), the
pip wheelhouse, and the Python packages.  Exit code 0 = everything required is present.

  .venv/bin/python scripts/check_offline.py            (or: ./run.sh --check-offline)
  .venv/bin/python scripts/check_offline.py --json
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VL_LOCAL_MODELS", "1")   # check the project-local caches, never ~/.cache
import offline_env  # noqa: E402

offline_env.setup()
import offline_manifest as om  # noqa: E402


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u in ("B", "KB") else f"{n:.1f} {u}"
        n /= 1024


def dir_size(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file() and not f.is_symlink()) if Path(p).is_dir() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows, groups = [], {}
    for it in om.items():
        ok = it.present()
        rows.append({"key": it.key, "group": it.group, "what": it.what, "present": ok, "required": it.required,
                     "bytes": it.size()})
        groups[it.group] = groups.get(it.group, 0) + it.size()
    pk = []
    for mod, what, req in om.python_packages():
        try:
            found = importlib.util.find_spec(mod) is not None
        except Exception:
            found = False
        pk.append({"module": mod, "what": what, "present": found, "required": req})
    wh = ROOT / "wheelhouse"
    wheels = sorted(wh.glob("*.whl")) if wh.is_dir() else []
    res = {"bundle": om.BUNDLE_MARK.is_file(), "models": rows, "groups": groups, "packages": pk,
           "wheelhouse": {"wheels": len(wheels), "bytes": dir_size(wh), "lock": (wh / "requirements-offline.txt").is_file()},
           "models_bytes": dir_size(om.MODELS)}
    missing = [r for r in rows if r["required"] and not r["present"]] + [p for p in pk if p["required"] and not p["present"]]
    res["ok"] = not missing
    if a.json:
        print(json.dumps(res, indent=1))
        return sys.exit(0 if res["ok"] else 1)
    print(f"Offline bundle check  ({ROOT})")
    print(f"  models/.bundle: {'yes' if res['bundle'] else 'NO - run scripts/prepare_offline.sh once while online'}\n")
    cur = None
    for r in rows:
        if r["group"] != cur:
            cur = r["group"]
            print(f"{cur}  ({human(groups[cur])})")
        mark = "ok " if r["present"] else ("MISSING" if r["required"] else "missing (optional)")
        print(f"   {mark:<18} {r['what']:<52} {human(r['bytes']) if r['present'] else ''}")
    print(f"\nModels folder total: {human(res['models_bytes'])}")
    print(f"Wheelhouse: {len(wheels)} wheels, {human(res['wheelhouse']['bytes'])}"
          + ("" if res["wheelhouse"]["lock"] else "  (no wheelhouse/requirements-offline.txt: a fresh offline install is not possible)"))
    print("\nPython packages (this environment):")
    for p in pk:
        mark = "ok " if p["present"] else ("MISSING" if p["required"] else "missing (optional)")
        print(f"   {mark:<18} {p['module']:<18} {p['what']}")
    print("\nREADY for offline use." if res["ok"] else
          f"\nNOT READY: {len(missing)} required item(s) missing. Run scripts/prepare_offline.sh while online.")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

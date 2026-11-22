#!/usr/bin/env python3
"""Download every model the app uses into models/ (run by scripts/prepare_offline.sh, once, online).

  .venv/bin/python scripts/prepare_offline.py [--langs fr,en] [--whisper small,medium]
                                              [--translate en,ar,sv] [--no-reading-view] [--from-cache/--no-from-cache]

* Models already in the usual caches (~/.cache/torch, ~/.cache/huggingface) are copied, not downloaded again.
* Writes models/.bundle (what was selected, sizes, date).  From then on the app keeps all its models
  inside the project folder (offline_env.py), online or offline.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["VL_LOCAL_MODELS"] = "1"
os.environ.pop("VL_OFFLINE", None)
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.pop(k, None)
import offline_env  # noqa: E402

offline_env.setup()
import offline_manifest as om  # noqa: E402


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u in ("B", "KB") else f"{n:.1f} {u}"
        n /= 1024


def copy_from_user_caches():
    """Reuse what the app already downloaded into ~/.cache before the bundle existed."""
    home = Path.home() / ".cache"
    copied = 0
    src = home / "torch" / "hub" / "checkpoints"
    dst = om.torch_ckpt_dir()
    if src.is_dir() and src.resolve() != dst.resolve():
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            if p.is_file() and p.suffix in (".th", ".pth", ".pt") and not (dst / p.name).exists():
                print(f"  copy {p.name} from ~/.cache/torch ({human(p.stat().st_size)})")
                shutil.copy2(p, dst / p.name)
                copied += 1
    src = home / "huggingface" / "hub"
    dst = om.hf_hub_dir()
    wanted = {"models--" + r.replace("/", "--") for r in list(om.MLX_REPOS.values()) + list(om.FW_REPOS.values())}
    if src.is_dir() and src.resolve() != dst.resolve():
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            if p.name in wanted and not (dst / p.name).exists() and (p / "snapshots").is_dir():
                # copy refs/ + snapshots/ with real files (the blobs/ symlink farm is not needed to load)
                try:
                    shutil.copytree(p / "snapshots", dst / p.name / "snapshots", symlinks=False)
                    if (p / "refs").is_dir():
                        shutil.copytree(p / "refs", dst / p.name / "refs")
                    print(f"  copy {p.name} from ~/.cache/huggingface")
                    copied += 1
                except OSError as e:  # broken cache: download it instead
                    shutil.rmtree(dst / p.name, ignore_errors=True)
                    print(f"  skip {p.name} ({e}); it will be downloaded")
    return copied


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default=",".join(om.DEFAULTS["langs"]),
                    help="song languages: wav2vec2 aligners + offline reading voices (fr,en,it,es)")
    ap.add_argument("--whisper", default=",".join(om.DEFAULTS["whisper"]), help="Whisper sizes (base,small,medium,large-v3)")
    ap.add_argument("--translate", default=",".join(om.DEFAULTS["translate"]), help="translation targets (en,ar,sv; empty = none)")
    ap.add_argument("--no-reading-view", action="store_true", help="skip the Reading view voices (5 Piper voices + Kokoro)")
    ap.add_argument("--no-from-cache", action="store_true", help="do not copy models from ~/.cache")
    a = ap.parse_args()
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    sel = {"langs": split(a.langs), "whisper": split(a.whisper), "translate": split(a.translate),
           "reading_view": not a.no_reading_view, "faster_whisper_on_mac": om.DEFAULTS["faster_whisper_on_mac"]}
    bad = [s for s in sel["whisper"] if s not in om.MLX_REPOS]
    if bad:
        sys.exit(f"unknown Whisper size(s): {bad}")

    om.MODELS.mkdir(exist_ok=True)
    print(f"Models folder: {om.MODELS}")
    print(f"  HF_HOME={os.environ['HF_HOME']}\n  TORCH_HOME={os.environ['TORCH_HOME']}")
    if not a.no_from_cache:
        print("Reusing models already downloaded before (~/.cache)...")
        print(f"  {copy_from_user_caches()} item(s) copied")

    results, t0 = [], time.time()
    its = om.items(sel)
    for i, it in enumerate(its, 1):
        tag = f"[{i}/{len(its)}] {it.what}"
        if it.present():
            print(f"{tag}: already here ({human(it.size())})")
            results.append((it, "ok", None))
            continue
        print(f"{tag}: downloading...", flush=True)
        t = time.time()
        try:
            it.fetch()
            ok = it.present()
            results.append((it, "ok" if ok else "missing", None if ok else "fetched but files not found"))
            print(f"    {'done' if ok else 'NOT FOUND after download'} ({human(it.size())}, {time.time() - t:.0f}s)")
        except Exception as e:  # keep going: report at the end
            results.append((it, "failed", f"{type(e).__name__}: {e}"))
            print(f"    FAILED: {type(e).__name__}: {e}")

    total = sum(it.size() for it, st, _ in results if st == "ok")
    fails = [(it, err) for it, st, err in results if st != "ok"]
    meta = {"created": time.strftime("%Y-%m-%d %H:%M"), "selection": sel, "apple_silicon": om.IS_APPLE_SILICON,
            "items": {it.key: {"what": it.what, "status": st, "bytes": it.size(), "error": err} for it, st, err in results},
            "total_bytes": total}
    om.BUNDLE_MARK.write_text(json.dumps(meta, indent=1))
    print(f"\nModels: {human(total)} in {om.MODELS}  ({time.time() - t0:.0f}s)")
    if fails:
        print("\nThese did not download (run the script again to retry):")
        for it, err in fails:
            print(f"  - {it.what}{'' if it.required else ' (optional)'}: {err}")
    req_fail = [it for it, _ in fails if it.required]
    sys.exit(1 if req_fail else 0)


if __name__ == "__main__":
    main()

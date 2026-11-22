"""Everything the app downloads lazily, in one list: used by scripts/prepare_offline.py (fetch) and
scripts/check_offline.py (verify).  Import offline_env first (it points the caches into models/).

Each item: key, group, what, required(bool), files() -> [Path] that must exist, fetch() -> None.
Selections (languages, Whisper sizes) come from models/.bundle (written by prepare_offline.py) or
the defaults below.
"""
import json
import os
import platform
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
BUNDLE_MARK = MODELS / ".bundle"
IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

DEFAULTS = {
    "langs": ["fr", "en"],              # wav2vec2 aligners + offline reading voices
    "whisper": ["small", "medium"],     # 'small' is the app default; 'medium' is better on singing
    "translate": ["en", "ar", "sv"],    # word-translation targets
    "reading_view": True,               # the experimental Reading view voices (5 French Piper voices + Kokoro)
    "faster_whisper_on_mac": ["small"], # CPU fallback if mlx-whisper ever fails to load on the Mac
}
DEMUCS = ["htdemucs", "mdx_extra"]      # app.SEP_PRESETS: fast / best
MLX_REPOS = {"base": "mlx-community/whisper-base-mlx", "small": "mlx-community/whisper-small-mlx",
             "medium": "mlx-community/whisper-medium-mlx", "large-v3": "mlx-community/whisper-large-v3-mlx"}
FW_REPOS = {"base": "Systran/faster-whisper-base", "small": "Systran/faster-whisper-small",
            "medium": "Systran/faster-whisper-medium", "large-v3": "Systran/faster-whisper-large-v3"}


def selection():
    sel = dict(DEFAULTS)
    try:
        sel.update({k: v for k, v in json.loads(BUNDLE_MARK.read_text()).get("selection", {}).items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return sel


def torch_ckpt_dir():
    return Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"


def hf_hub_dir():
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _hf_snapshot_files(repo):
    """Files of the newest snapshot of a cached HF repo ([] if none)."""
    d = hf_hub_dir() / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not d.is_dir():
        return []
    snaps = sorted(d.iterdir(), key=lambda p: p.stat().st_mtime)
    # broken symlinks are returned too, so a half-copied cache counts as missing
    return [p for p in snaps[-1].rglob("*") if p.is_file() or p.is_symlink()] if snaps else []


class Item:
    def __init__(self, key, group, what, files, fetch, required=True, note=""):
        self.key, self.group, self.what, self._files, self._fetch = key, group, what, files, fetch
        self.required, self.note = required, note

    def files(self):
        try:
            return [Path(p) for p in self._files()]
        except Exception:
            return []

    def present(self):
        fs = self.files()
        return bool(fs) and all(p.is_file() and p.stat().st_size > 0 for p in fs)

    def size(self):
        return sum(p.resolve().stat().st_size for p in self.files() if p.exists())

    def fetch(self):
        return self._fetch()


def items(sel=None):
    sel = sel or selection()
    out = []

    # ---- Demucs (separation)
    def demucs_files(name):
        import yaml  # demucs depends on PyYAML
        import demucs
        root = Path(demucs.__file__).parent / "remote"
        sigs = yaml.safe_load((root / f"{name}.yaml").read_text())["models"]
        names = {ln.strip().split("-")[0]: ln.strip() for ln in (root / "files.txt").read_text().splitlines() if ln.strip()}
        return [torch_ckpt_dir() / names[s] for s in sigs]

    def demucs_fetch(name):
        from demucs.pretrained import get_model
        get_model(name)

    for name in DEMUCS:
        out.append(Item(f"demucs:{name}", "Separation (Demucs)", f"Demucs {name}",
                        lambda n=name: demucs_files(n), lambda n=name: demucs_fetch(n),
                        note="fast" if name == "htdemucs" else "best quality"))

    # ---- Whisper (transcription)
    def hf_fetch(repo):
        from huggingface_hub import snapshot_download
        snapshot_download(repo)

    def fw_fetch(size):
        from faster_whisper.utils import download_model
        download_model(size)

    fw_sizes = list(sel["whisper"])
    if IS_APPLE_SILICON:
        for s in sel["whisper"]:
            out.append(Item(f"whisper-mlx:{s}", "Lyrics (Whisper)", f"mlx-whisper {s} (Apple GPU)",
                            lambda r=MLX_REPOS[s]: _hf_snapshot_files(r), lambda r=MLX_REPOS[s]: hf_fetch(r)))
        fw_sizes = list(sel.get("faster_whisper_on_mac") or [])
    for s in fw_sizes:
        out.append(Item(f"whisper-fw:{s}", "Lyrics (Whisper)", f"faster-whisper {s}" + (" (CPU fallback)" if IS_APPLE_SILICON else ""),
                        lambda r=FW_REPOS[s]: _hf_snapshot_files(r), lambda s=s: fw_fetch(s),
                        required=not IS_APPLE_SILICON))

    # ---- wav2vec2 (word / letter alignment)
    import align

    def w2v_files(lang):
        import torchaudio
        b = getattr(torchaudio.pipelines, align.BUNDLES[lang])
        return [torch_ckpt_dir() / os.path.basename(b._path)]

    def w2v_fetch(lang):
        align._load(lang)

    for lang in sel["langs"]:
        if lang in align.BUNDLES:
            out.append(Item(f"wav2vec2:{lang}", "Alignment (wav2vec2)", f"wav2vec2 aligner ({lang}) {align.BUNDLES[lang]}",
                            lambda l=lang: w2v_files(l), lambda l=lang: w2v_fetch(l)))

    # ---- offline reading voices (Read, then sung / Punctuation pacing fallback)
    import offline_voice as ov
    keys = []
    for lang in sel["langs"]:
        for k in ov.VOICES.get(lang, ()):
            if k not in keys:
                keys.append(k)
    for k in keys:
        out.append(Item(f"piper:{k}", "Reading voice (Piper)", f"Piper {k}",
                        lambda k=k: [ov.model_path(k), Path(str(ov.model_path(k)) + ".json")],
                        lambda k=k: ov.ensure(k), required=k.startswith("fr_FR-siwis"),
                        note="offline voice for Read, then sung"))

    # ---- experimental Reading view (5 French Piper voices + Kokoro)
    if sel.get("reading_view", True):
        import reading
        for k in reading.PIPER_VOICES:
            if k in keys:
                continue
            out.append(Item(f"piper:{k}", "Reading view (Piper)", f"Piper {k}",
                            lambda k=k: [reading.MODELS / "piper" / f"{k}.onnx", reading.MODELS / "piper" / f"{k}.onnx.json"],
                            lambda k=k: reading.ensure_piper(k), required=False))
        out.append(Item("kokoro", "Reading view (Kokoro)", "Kokoro v1.0 fp16 + voices",
                        lambda: [reading.MODELS / "kokoro" / "kokoro-v1.0.fp16.onnx", reading.MODELS / "kokoro" / "voices-v1.0.bin"],
                        reading.ensure_kokoro, required=False))

    # ---- word translation
    import word_translate as wt
    need = []
    for lang in sel["translate"]:
        for k in wt.NEEDS.get(lang, []):
            if k not in need:
                need.append(k)

    def wt_files(k):
        d = wt.MDIR / k
        return [wt._ok_marker(k)] + ([p for p in d.rglob("*") if p.is_file() and p.name != ".ok"] if d.is_dir() else [])

    def wt_fetch(k):
        if not wt.asset_ready(k):
            wt._download_asset(k, lambda g, t: None)

    for k in need:
        out.append(Item(f"translate:{k}", "Word translation", wt.ASSETS[k]["label"],
                        lambda k=k: wt_files(k), lambda k=k: wt_fetch(k)))
    return out


def python_packages():
    """Import names checked by check_offline.py: (module, what, required)."""
    return [("flask", "web server", True), ("torch", "PyTorch", True), ("torchaudio", "wav2vec2 aligners", True),
            ("demucs", "separation", True), ("faster_whisper", "Whisper (CPU)", not IS_APPLE_SILICON),
            ("mlx_whisper", "Whisper (Apple GPU)", IS_APPLE_SILICON), ("soundfile", "audio IO", True),
            ("parselmouth", "Praat (intonation, PSOLA)", False), ("audiotsm", "WSOLA stretcher", False),
            ("edge_tts", "online reading voice", False), ("cmudict", "English silent letters", False),
            ("piper", "offline reading voice", True), ("onnx", "Piper word timings", False),
            ("kokoro_onnx", "Reading view Kokoro", False), ("ctranslate2", "translation engine", False),
            ("sentencepiece", "translation tokenizer", False), ("simplemma", "lemmas", False),
            ("spacy", "French grammar", False), ("fr_core_news_sm", "spaCy French model", False),
            ("transformers", "mBERT word matcher", False)]

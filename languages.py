"""Languages offered in the UI. To add one, append a line: ("sv", "Swedish").
Codes are Whisper language codes (ISO 639-1); Whisper supports ~99 languages.
"auto" lets Whisper detect the language itself."""
LANGUAGES = [
    ("auto", "Auto-detect"),
    ("en", "English"),
    ("it", "Italian"),
    ("es", "Spanish"),
    ("fr", "French"),
    # ("sv", "Swedish"),   # <- uncomment to add Swedish
]

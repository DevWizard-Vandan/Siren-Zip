"""Fixed audio layouts supported by experimental archival profiles."""

LAYOUTS = {
    "opus": ("audio.opus", "opus-ogg-copy"),
    "opus-mka": ("audio.mka", "opus-matroska-copy"),
    "aac": ("audio.m4a", "aac-m4a-copy"),
    "none": (None, "none"),
}


def audio_layout(format_name):
    if format_name not in LAYOUTS:
        raise ValueError("Unsupported archive audio format")
    return LAYOUTS[format_name]


def format_from_codec(codec):
    for name, (_, value) in LAYOUTS.items():
        if codec == value:
            return name
    raise ValueError("Unsupported archive audio codec")

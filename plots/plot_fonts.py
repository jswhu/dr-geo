"""Choose a local sans-serif font and report the actual family in figure QA."""
from matplotlib import font_manager


def figure_font():
    for family in ("Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise RuntimeError("Install Arial, Liberation Sans or DejaVu Sans.")

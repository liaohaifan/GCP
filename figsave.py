import os
import tempfile
from pathlib import Path
import matplotlib

# Use a non-interactive backend when DISPLAY is not available.
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


class FigSaver:
    """
    Unified Matplotlib saver:
      - safe Agg backend for headless runs
      - atomic replace to avoid half-written files
      - overwrite without accumulating suffixes
    """
    def __init__(self, root: str, subdir: str = "results_pic", ext: str = "png", dpi: int = 200):
        self.root = Path(root)
        self.save_dir = self.root / subdir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.ext = ext
        self.dpi = dpi

    def save(self, name: str):
        """
        Save the current figure to <root>/<subdir>/<name>.<ext>, then close.
        """
        out_path = self.save_dir / f"{name}.{self.ext}"
        # Temporary file + atomic replace
        with tempfile.NamedTemporaryFile(dir=str(self.save_dir), delete=False, suffix=f".{self.ext}") as tmp:
            tmp_name = tmp.name
        try:
            plt.tight_layout()
            plt.savefig(tmp_name, dpi=self.dpi, bbox_inches="tight")
            os.replace(tmp_name, out_path)
            print(f"[figure] saved -> {out_path}")
        finally:
            try:
                if os.path.exists(tmp_name):
                    os.remove(tmp_name)
            except Exception:
                pass
        plt.close()
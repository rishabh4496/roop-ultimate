"""Generate Tauri desktop icons from the repository-root icon.png using Pillow."""
from __future__ import annotations

from pathlib import Path

from PIL import Image


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    src_path = repo_root / "icon.png"
    out_dir = script_dir.parent / "src-tauri" / "icons"
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as raw:
        img = raw.convert("RGBA")
        if img.width != img.height:
            side = max(img.width, img.height)
            canvas = Image.new("RGBA", (side, side), (14, 14, 15, 255))
            canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
            img = canvas

        targets = {
            "32x32.png": (32, 32),
            "128x128.png": (128, 128),
            "128x128@2x.png": (256, 256),
            "icon.png": (512, 512),
        }
        for filename, size in targets.items():
            resized = img.resize(size, Image.Resampling.LANCZOS)
            resized.save(out_dir / filename, format="PNG")

        ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
        img.save(out_dir / "icon.ico", format="ICO", sizes=ico_sizes)

    print(f"Generated icons in {out_dir}")


if __name__ == "__main__":
    main()

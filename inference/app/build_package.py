"""Package the Python app with the board runner and Qwen tokenizer."""

import argparse
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parents[1]
APP_ID = "qwen_chat"
FILES = (
    "app.yaml", "main.py", "engine.py", "repeat_profile.py", "web_server.py",
    "conversation.py", "media.py", "screen_ui.py", "vision.py", "bin/qwen_vision_linear",
    "assets/icon.png", "assets/index.html", "assets/chat.css", "assets/chat.js",
    "model/tokenizer.json", "model/chat_template.jinja", "model/frozen-deployment.json", "bin/qwen_chat_runner",
)


def create_icon(path):
    icon = Image.new("RGBA", (512, 512))
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle((0, 0, 511, 511), radius=104, fill="#152539")
    draw.rounded_rectangle((98, 126, 413, 344), radius=67, fill="#94e5cd")
    draw.polygon(((144, 313), (144, 396), (228, 332)), fill="#94e5cd")
    for x in (183, 256, 329):
        draw.ellipse((x - 17, 235 - 17, x + 17, 235 + 17), fill="#152539")
    icon.resize((128, 128), Image.Resampling.LANCZOS).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--vision-runner", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    args = parser.parse_args()
    for directory in ("assets", "bin", "model", "dist"):
        (ROOT / directory).mkdir(exist_ok=True)
    runner = ROOT / "bin/qwen_chat_runner"
    shutil.copyfile(args.runner, runner)
    runner.chmod(0o755)
    vision_runner = ROOT / "bin/qwen_vision_linear"
    shutil.copyfile(args.vision_runner, vision_runner)
    vision_runner.chmod(0o755)
    for name in ("tokenizer.json", "chat_template.jinja"):
        shutil.copyfile(args.tokenizer_dir / name, ROOT / "model" / name)
    create_icon(ROOT / "assets/icon.png")
    version = next(line.split(":", 1)[1].strip()
                   for line in (ROOT / "app.yaml").read_text().splitlines() if line.startswith("version:"))
    output = ROOT / "dist" / f"{APP_ID}_v{version}.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as package:
        for name in FILES:
            package.write(ROOT / name, f"{APP_ID}/{name}")
        package.write(REPOSITORY_ROOT / "LICENSE", f"{APP_ID}/LICENSE")
        package.write(REPOSITORY_ROOT / "NOTICE", f"{APP_ID}/NOTICE")
        package.write(args.tokenizer_dir / "LICENSE", f"{APP_ID}/model/LICENSE-Qwen3.5-2B")
    with ZipFile(output) as package:
        if package.testzip() is not None:
            raise RuntimeError("App package integrity check failed")
    print(output)


if __name__ == "__main__":
    main()

"""Packs the training code into self-contained notebooks: nothing to install or copy by hand."""

import base64
import io
import json
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for p in sorted((root / "avatar").rglob("*.py")):
        t.add(p, p.relative_to(root))
CODE = base64.b85encode(buf.getvalue()).decode()

SETUP = f'''# 1. Setup. If a window asks for Google Drive, allow it: your progress is kept there.
import base64, io, os, subprocess, sys, tarfile
from pathlib import Path
CODE = r"""{CODE}"""
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycocotools", "pyarrow", "safetensors", "transformers>=5.0", EXTRA], check=True)
APP = Path("/tmp/divuze-avatar"); APP.mkdir(exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b85decode(CODE)), mode="r:xz").extractall(APP, filter="data")
os.environ["PYTHONPATH"] = str(APP); sys.path.insert(0, str(APP))
import torch
assert torch.cuda.is_available(), "No GPU. Colab: Runtime > Change runtime type > T4 GPU. Kaggle: Accelerator > GPU"
print("GPU:", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9), "GB")
DATA = Path("/content/data" if os.path.exists("/content") else "/tmp/data")
if os.path.exists("/kaggle/working"): RUNS = Path("/kaggle/working/runs")
elif os.path.exists("/content"):
    from google.colab import drive
    drive.mount("/content/drive"); RUNS = Path("/content/drive/MyDrive/divuze-avatar/runs")
else: RUNS = Path("runs").resolve()
RUNS.mkdir(parents=True, exist_ok=True)
def run(*a):
    p = subprocess.Popen([sys.executable, "-u", "-m", *map(str, a)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Loading weights" not in line and "Warning" not in line: print(line, end="", flush=True)
    assert p.wait() == 0, "This step failed. Copy the last lines above and send them to Claude."
print("Saving to", RUNS)'''


def book(name: str, title: str, about: str, cells: list[str], extra: str = "tqdm") -> None:
    how = (
        "**How to run**\n\n1. Choose a GPU. Colab: *Runtime > Change runtime type > T4 GPU*. "
        "Kaggle: *Accelerator > GPU*, and *Internet > On*.\n"
        "2. *Run all*.\n3. When it ends, download the zip from the last cell and give it to Claude.\n\n"
        "If it disconnects, choose *Run all* again. It continues from the last save."
    )
    md = f"# {title}\n\n{about}\n\n{how}"
    src = [("markdown", md), ("code", SETUP.replace("EXTRA", repr(extra))), *(("code", c) for c in cells)]
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(keepends=True),
                   **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(src)],
    }  # fmt: skip
    out = root / "notebooks" / f"{name}.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(out.name, out.stat().st_size // 1024, "KB")


def reader(num: int, task: str, title: str, about: str) -> None:
    check = f'''# 2. Quick check of every step on a few photos (about 3 to 5 minutes), before the long run
if not (RUNS / "{task}" / "frozen" / "state.pt").exists() and not (RUNS / "{task}" / "best").exists():
    run("avatar.prepare", "{task}", "--raw", DATA / "raw", "--out", DATA / "{task}-check", "--limit", 240)
    run("avatar.train_reader", "{task}", "--data", DATA / "{task}-check", "--out", "/tmp/check", "--steps1", 40, "--steps2", 20, "--batch", 16, "--every", 20, "--save", 20)
print("CHECK PASSED")'''
    full = f'''# 3. The real training. Progress is saved every 500 steps
run("avatar.prepare", "{task}", "--raw", DATA / "raw", "--out", DATA / "{task}")
run("avatar.train_reader", "{task}", "--data", DATA / "{task}", "--out", RUNS)'''
    look = f'''# 4. Look at the answers on photos that were never used in training
from avatar.show import pictures
pictures(RUNS / "{task}" / "best", DATA / "{task}")'''
    pack = f'''# 5. The file to give to Claude
import shutil
z = shutil.make_archive(str(RUNS / "{task}_trained"), "zip", RUNS / "{task}" / "best")
print("Your trained model:", z)
try:
    from google.colab import files; files.download(z)
except ImportError: print("Download it from the Output panel on the right")'''
    book(f"{num}_{task}", title, about, [check, full, look, pack])


reader(1, "face", "Model 1: face reader",
       "Reads a face photo: 70 points, hair, beard and glasses. Transfer learning from DINOv2.")  # fmt: skip
reader(2, "body", "Model 2: body reader",
       "Reads a full-body photo: 17 body points and the outline. Transfer learning from DINOv2.")  # fmt: skip
reader(3, "garment", "Model 3: garment reader",
       "Reads a garment photo: the cut-out, type, sleeves, neck and length. Transfer learning from DINOv2.")  # fmt: skip

book("4_tryon", "Model 4: try-on diffusion transformer",
     "Photo of a garment in, the complete garment out, front and back. "
     "Transfer learning from PixArt-Sigma, a 623M diffusion transformer. LoRA add-ons and new inputs are trained: 18M.",
     ['''# 2. Get the training photos (5 GB download, about 10,500 garments; roughly 10 to 20 minutes)
run("avatar.tryon_data", "--raw", DATA / "raw", "--out", DATA / "tryon")''',
      '''# 3. Quick check of every step (about 5 minutes), before the long run
if not (RUNS / "tryon" / "state.pt").exists() and not (RUNS / "tryon" / "best").exists():
    run("avatar.train_tryon", "--data", DATA / "tryon", "--out", "/tmp/check", "--steps", 20, "--every", 10, "--save", 20, "--dev-n", 6, "--test-n", 3, "--sample-steps", 4)
print("CHECK PASSED")''',
      '''# 4. The real training. It prints how many minutes are left. Progress is saved every 1000 steps
run("avatar.train_tryon", "--data", DATA / "tryon", "--out", RUNS, "--save", 1000)
from IPython.display import Image, display
display(Image(str(RUNS / "tryon" / "best" / "examples.jpg")))''',
      '''# 5. The file to give to Claude
import shutil
z = shutil.make_archive(str(RUNS / "tryon_trained"), "zip", RUNS / "tryon" / "best")
print("Your trained model:", z)
try:
    from google.colab import files; files.download(z)
except ImportError: print("Download it from the Output panel on the right")'''],
     extra="diffusers>=0.36")  # fmt: skip

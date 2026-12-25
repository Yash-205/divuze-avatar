# Divuze

Your photos become a 3D cartoon avatar. A photo of a garment is completed (front and back) and put on that avatar.

See [docs/STATUS.md](docs/STATUS.md) for what is complete and what is left.

## Start

Double-click `start.command` (Mac), or:

```
python3 -m venv .venv && .venv/bin/pip install -e . && .venv/bin/python -m avatar.app
```

Your browser opens the page. If port 8000 is taken, the next free one is used, and the window prints the address. It works before any model is trained: set the avatar by hand and use garment photos on a plain background.

## Train the models

Run the notebooks in `notebooks/` on a GPU (Colab T4 is enough). Each ends with a zip. Put the zip in `weights/` and restart.

| Notebook | Model | Starts from | Learns from |
|---|---|---|---|
| `1_face` | face reader: 70 points, hair, beard, glasses | DINOv2-small, LoRA | Face Synthetics, CelebA |
| `2_body` | body reader: 17 points, outline | DINOv2-small, LoRA | COCO |
| `3_garment` | garment reader: cut-out, type, sleeves, neck, length | DINOv2-small, LoRA | Fashionpedia |
| `4_tryon` | try-on diffusion transformer: completes the garment | PixArt-Sigma 0.6B, LoRA and new inputs | DeepFashion, 8,237 garments with front and back |

Every model is compared with a simple method on photos it never saw. The website uses the try-on model only if it beats simply mirroring the front.

## How it fits together

1. `avatar/contract.py` fixes the exact output of every model. Nothing else is accepted, so the website and the models can change separately.
2. `avatar/predict.py` turns model answers into those outputs.
3. `avatar/tryon.py` paints the missing side and hidden parts of the garment. Visible cloth is copied back exactly.
4. `avatar/atlas.py` lays the complete garment onto the cut of the 3D garment.
5. `web/src/` builds the avatar and clothes from distance functions, in the browser, with three.js.

Photos are read in memory and not stored. The avatar and wardrobe stay in the browser.

## Checks

```
.venv/bin/pip install -e ".[dev]" && .venv/bin/python -m pytest
cd web && npm install && npm test && npm run build
```

## Limits

- The training sets are for research and learning only. Do not sell models trained on them.
- Coats that are worn open are closed on the avatar.
- With one photo and no trained try-on model, the back is a mirrored copy of the front.

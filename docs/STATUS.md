# Status: what is complete and what is left

As of 25 December 2026.

The website, 3D avatar, training code, and all four training runs are complete. The three readers (face, body, garment) beat their baselines and are active; the try-on model ran 6,000 steps and was held back by its safeguard (`use_model: false`).

## Complete

| Part | What it does | Where |
| --- | --- | --- |
| Website | Avatar and wardrobe on computer and phone | `web/src/`, `avatar/app.py` |
| 3D avatar | Face, hair, beard, glasses, skin, body and height, set by hand | `web/src/figure.js`, `web/src/look.js` |
| 3D garments | 8 types with sleeves, neck, collar, length and fit | `web/src/figure.js` |
| Putting cloth on the avatar | Cuts a garment photo into front, back and sleeves | `avatar/atlas.py` |
| Fixed outputs | Refuses any model answer outside the agreed format | `avatar/contract.py` |
| Training code | One notebook for each of the four models | `notebooks/` |
| Connecting trained models | Put the zip in `weights/` and restart | `avatar/app.py`, `avatar/predict.py` |
| Tests | 64 for the code, 6 for the 3D shapes; all pass | `tests/`, `web/test/` |
| Documents | Requirements, research, interview guide, this page | `docs/` |

## Done: GPU training

Trained on Kaggle Tesla T4 GPU (24 Dec 2026).

- [x] Train the try-on model, `notebooks/4_tryon.ipynb` (~6.5 hours; `51.8%` likeness vs `58.7%` mirrored front, `use_model: false`)
- [x] Train the garment reader, `notebooks/3_garment.ipynb` (`77.0%` vs `25.7%` baseline)
- [x] Train the face reader, `notebooks/1_face.ipynb` (`91.2%` vs `24.1%` baseline)
- [x] Train the body reader, `notebooks/2_body.ipynb` (`87.2%` vs `32.5%` baseline)
- [x] Put each zip in `weights/` and verify unpacking/loading

## Left: after training

- [x] Write the test scores in the results table of [INTERVIEW.md](INTERVIEW.md)
- [ ] Try real photos of several people and garments, and fix what looks wrong
- [ ] Retrain the try-on model so it keeps the front photo's colour/pattern and beats mirroring
- [ ] Record a short demo video for the resume

## Not built

- **Size chart in cm.** Fit is chosen by hand: tight, regular or loose.
- **Open jackets.** They appear closed on the avatar.
- **Public website.** It runs only on your own computer.

## What works with and without each model

| Model | Without it | With it |
| --- | --- | --- |
| Face reader | Set the face by hand | The face comes from your photo |
| Body reader | Set the body by hand | The body comes from your photo |
| Garment reader | Garment must be on a plain background; type and sleeves are guessed | Someone can be wearing the garment |
| Try-on model | The missing side is a mirrored copy | The missing side is painted by the model |

## Known results and open questions

- Face reader: **`91.2%`** vs `24.1%` baseline (`1.76%` point error). Active locally.
- Body reader: **`87.2%`** vs `32.5%` baseline (`2.56%` point error). Active locally.
- Garment reader: **`77.0%`** vs `25.7%` baseline (`82.0%` garment IoU). Active locally.
- Try-on DiT (first 6,000-step run): **`51.8%`** likeness / `41.6` colour error vs `58.7%` / `10.2` mirrored front (`-7.0%`, 95% CI `-8.8%` to `-5.1%`). It learned coherent garment shapes/textures but wrong colours/patterns, so `use_model: false` keeps mirroring active until retrained.
- How long a future active try-on model takes per garment on a Mac (not exercised yet while `use_model: false`).

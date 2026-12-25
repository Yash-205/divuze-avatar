# Interview guide

## In 30 seconds

“Divuze lets you try clothes on a 3D cartoon of yourself. Three small vision models read your face, your body and the garment. A diffusion transformer paints the side of the garment that isn’t in the photo. Then 3D code in the browser puts the garment on your avatar. I fine-tuned all four from open models instead of calling an API.”

## In 2 minutes

1. **Problem:** a shop photo shows one side of a garment on someone else’s body.
2. **Key idea:** split the work. Models handle what must be learned, and code handles what geometry can solve. The try-on model completes the garment and never sees the person.
3. **Models:** three readers share a frozen DINOv2 with small add-ons. The try-on model is PixArt-Sigma with new inputs and LoRA, 18.3 million trained numbers out of 623 million.
4. **Fixed outputs:** each model must answer in a strict format, so the website was built and tested before training.
5. **Honest check:** the try-on model is used only if it beats mirroring the front on garments it never saw.

## Resume lines

- Built a 3D avatar try-on app with four fine-tuned vision models (face `91.2%` vs `24.1%`, body `87.2%` vs `32.5%`, garment `77.0%` vs `25.7%` on unseen test sets), a FastAPI server and a three.js front end that needs no 3D files.
- Adapted a 623M-parameter diffusion transformer to complete garments from one photo, training 2.9% of its weights with LoRA on 7,445 front and back pairs; gated deployment behind an automated baseline check that held back the first 6,000-step run (`51.8%` vs `58.7%` mirrored front, `-7.0%` likeness gain) so the app kept mirroring until retrained.
- Designed strict model outputs that let the website, models and tests be developed separately.

## Questions to expect

### Why is the avatar not an input to the try-on model?

The back of a shirt is the same whoever wears it. Keeping the avatar out means one result works for every body, the model has less to learn, and turning the avatar costs nothing.

### Why a diffusion transformer and not a GAN or a U-Net?

The missing back has many possible answers, and diffusion handles that without averaging them into a blur. In a transformer, front and back are just more tokens in the same attention, so cloth can pass between them without extra parts.

### Why PixArt-Sigma?

It is small enough to fine-tune on a free 16 GB GPU: 0.6 billion numbers against 2.6 billion for SDXL.

### What exactly did you train, and what did you take?

Taken and frozen: DINOv2-small, the PixArt-Sigma weights and its image autoencoder. Trained: the three readers’ output parts, all LoRA layers, the new input layer, the layer that brings in garment features, and the front and back codes.

### What is LoRA?

Instead of changing a large weight matrix, you add the product of two thin matrices and train only those. The second starts at zero, so training begins from the original model.

### How do you stop it from changing the real garment?

Visible cloth is copied back over the result, with a soft edge a few pixels wide. The model decides only the parts that weren’t visible.

### How do you know it works?

It is given the front of garments it never saw and must produce the back. The result is compared with the real back by DINOv2 likeness and colour error. The same scores are computed for mirroring the front and for one flat colour. The gain needs a 95% range above zero.

### Could a customer’s garment be in the training set?

The split is by product number, so all colours and photos of one product stay on the same side of the split.

### Why cartoon and not realistic?

A model that repaints clothes on real people’s photos can be misused to undress them. A cartoon that is always clothed removes that risk and still shows colour, pattern and length.

### How does the website work without the models?

Each model’s output has a fixed list of fields, ranges and words. Samples in that format stood in for the models while the website was built. Anything outside the format is refused with a clear message.

### How does the 3D part work without 3D files?

Shapes are distance functions. Joining two shapes smoothly takes one line of maths, so a nose blends into a face and a sleeve into a shoulder. Surface nets turn them into triangles in the browser.

### What would you improve next?

Open jackets, a size chart in cm, real cloth draping, and training data that is free for commercial use.

## Problems met and fixes

| Problem | Cause | Fix |
| --- | --- | --- |
| Only 430 garments with front and back in the first dataset | A reduced copy of DeepFashion | Switched to the full copy: 8,237 pairs |
| Face error exploded on side views | It was divided by the distance between the eyes, which is near zero from the side | Divide by the size of the face |
| Layered clothes were labelled sleeveless | The sleeve was hidden under a jacket | Mark the label as unknown |
| Armpits filled in on flat T-shirts | The step that closes holes was too strong for flat photos | Close holes only for worn garments |
| Dress hems looked torn | The inner surface did not follow the pleats | Use the same pleats inside and outside |
| Website failed to start on a Mac | Another program was using port 8000 | Use the next free port |

## Results

Trained on Kaggle Tesla T4 GPU (24 Dec 2026).

| Model | Score on unseen photos | Simple method |
| --- | --- | --- |
| Face reader | `91.2%` (`1.76%` point error, `96.2%` close; skin `94.6%`, hair `92.3%`, eyeglasses `99.9%`) | `24.1%` (`21.9%` point error) |
| Body reader | `87.2%` (`2.56%` point error, `89.2%` close; person outline `85.2%`) | `32.5%` (`12.4%` point error, outline `45.9%`) |
| Garment reader | `77.0%` (garment outline `82.0%`, sleeve `72.2%`, traits `69.8%–85.1%`) | `25.7%` (outline `50.9%`) |
| Try-on, likeness to the real back | `51.8%` likeness, `41.6` colour error (`-7.0%` vs mirroring; `use_model: false`, held back by safeguard) | `58.7%` likeness / `10.2` colour error (mirrored front); `44.4%` / `7.8` (one colour) |

## What is already proven

- 64 Python tests and 6 3D tests pass. They run every garment option, all sliders at both ends and bad uploads.
- With its changes switched off, the adapted transformer gives the same output as the original PixArt code.
- All four models completed full training on Kaggle T4. The three readers (face, body, garment) beat their baselines by 51–67 points and are unpacked and active locally; the try-on safeguard correctly held back the first 6,000-step run (`use_model: false`).

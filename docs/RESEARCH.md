# Research: why, what and how

## Choices and what was rejected

| Part | Chosen | Rejected | Why |
| --- | --- | --- | --- |
| Output | 3D cartoon avatar | Edited photo of the person | An edited photo can be misused to undress people. An avatar also turns, and works for every garment. |
| Reading photos | Frozen [DINOv2](https://arxiv.org/abs/2304.07193)-small plus trained add-ons | A network from scratch | Its features already work across image types, so far fewer labelled photos are needed. |
| Number of readers | Three, sharing one frozen base | One model for everything | Labels come from different datasets, and each reader can be retrained alone. |
| Adapting big models | [LoRA](https://arxiv.org/abs/2106.09685) | Training every weight | It freezes the original weights, so the trained file is small and training fits on one GPU. |
| Completing the garment | Diffusion transformer, [PixArt-Sigma](https://arxiv.org/abs/2403.04692) | SDXL | 0.6 billion numbers against 2.6 billion, so a free 16 GB GPU can fine-tune it. |
| Input to the try-on model | Garment only | Garment plus avatar | The back of a shirt does not depend on who wears it. One result fits every avatar. |
| 3D shapes | Distance functions turned into a mesh in the browser | A ready-made 3D character | Every slider changes the real shape, joins stay smooth, and the design is original. |
| Putting cloth on the body | Fixed cloth layout per garment part | Cloth simulation | It gives the same result every time and rebuilds quickly. Real draping is the cost. |

A close published idea is [CatVTON](https://arxiv.org/abs/2407.15886). It also puts pictures side by side in one diffusion model and trains only the attention, 49.57 million of 899.06 million numbers. It dresses photos of real people. Divuze uses the side-by-side idea for the front and back of one garment instead.

## Photo readers

Each reader trains about 1.6 million numbers on top of a frozen base; the whole network has 23.6 million.

1. The photo is cropped to 336 x 336 pixels, which gives 24 x 24 patches.
2. DINOv2 features are taken after layers 3, 6, 9 and 12, so both fine detail and meaning are available.
3. A small decoder grows them to 96 x 96 and predicts the outline and one heat map per point.
4. The average position in each heat map gives the point. This is finer than one cell and can be trained directly.
5. Attention pooling gives the yes/no and multiple-choice answers, such as beard or sleeve length.

Training has two stages: 3,000 steps with the base frozen, then 5,000 steps with LoRA of rank 8. The version with the better score on held-out photos is kept.

Datasets do not label everything, so a missing label is skipped, never counted as “no”. Rare answers get more weight, and accuracy is averaged over answers so that always guessing the common one scores badly.

## Try-on diffusion transformer

It trains 18.3 million of 623.1 million numbers: 16.5 million in LoRA of rank 32 and 1.8 million in new layers.

| Change to PixArt-Sigma | Reason |
| --- | --- |
| 10 input channels instead of 4: noisy picture 4, visible cloth 4, visible mask 1, outline 1 | The model must know which cloth is real and where the garment ends |
| New channels start at zero | The first step behaves exactly like the original model, which a test confirms |
| DINOv2 features of the garment replace the text input | A picture describes cloth better than words |
| Front and back are two panels in one attention | Colour and pattern can be carried from one side to the other |
| Both panels use the same position code plus a learned side code | Each panel looks like a normal single image to the pretrained model |

**Training data trick.** The model gets a garment photographed from both sides. The back is hidden 55% of the time, the front 30%, and random patches the rest, like arms, hair and bags. The hidden cloth is the answer it must paint.

**Loss.** It predicts the added noise. Only real cloth counts, and hidden cloth counts five times more than visible cloth. [Min-SNR weighting](https://arxiv.org/abs/2303.09556) balances easy and hard noise levels; its authors report 3.4 times faster convergence.

**Making a picture.** [DPM-Solver++](https://arxiv.org/abs/2211.01095) needs only 15 to 20 steps, and Divuze uses 20 with guidance 1.5. Visible cloth is copied back exactly at the end, so the model can never change what was in the photo.

## 3D avatar and cloth

1. Head, hair, body and garment are each written as a function that gives the distance to the surface.
2. Surface nets turn each function into triangles. Empty blocks are skipped for speed.
3. Every point is moved onto the exact surface, so shading is smooth even with few triangles.
4. The garment picture is cut into torso front, torso back and four sleeve halves. The armpits are found from dents in the outline.
5. The browser wraps those pieces around the 3D garment by angle, so patterns stretch less at the sides.

## Training data

Three of the five datasets allow non-commercial research only, so models trained on them can’t be sold. Photos are split 90 / 5 / 5 by person or product where known, so test photos are new to the model.

| Model | Dataset | Used here | Licence |
| --- | --- | --- | --- |
| Face | [Face Synthetics](https://github.com/microsoft/FaceSynthetics) | 30,000 computer-made faces: 70 points and outlines | Non-commercial research |
| Face | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | 40,000 real faces: 16 of its 40 yes/no labels | Non-commercial research |
| Body | COCO keypoints 2017 | Up to 60,000 photos: 17 points and person outline | Photos keep their Flickr terms (to confirm) |
| Garment | [Fashionpedia](https://fashionpedia.github.io/home/data_license.html) | Cut-outs, type, sleeves, neck, length, fit | Labels CC BY 4.0; photos keep their own terms |
| Try-on | [DeepFashion](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html), from a [Hugging Face copy](https://huggingface.co/datasets/zhengchong/DeepFashion) | 24,295 photos of 10,534 garments; 8,237 garments have front and back | Non-commercial research |

Of the 8,237 pairs, 7,445 are for training, 401 for tuning and 391 for the final test.

## Sources

- Returns: [NRF, 2025 Retail Returns Landscape](https://www.nrf.com/research/2025-retail-returns-landscape)
- Models: [DINOv2](https://arxiv.org/abs/2304.07193), [PixArt-Sigma](https://arxiv.org/abs/2403.04692), [CatVTON](https://arxiv.org/abs/2407.15886)
- Methods: [LoRA](https://arxiv.org/abs/2106.09685), [Min-SNR](https://arxiv.org/abs/2303.09556), [DPM-Solver++](https://arxiv.org/abs/2211.01095)

# Divuze product requirements

Dec 24, 2026 · @Yash

Divuze turns your photos into a 3D cartoon avatar and puts clothes from ordinary garment photos on it. The website works today with controls set by hand. The four models are ready to train but not trained yet.

## Problem

People can’t try clothes on before they buy online, so many come back. US retailers expected 19.3% of online sales to be returned in 2025 ([NRF](https://www.nrf.com/research/2025-retail-returns-landscape)). A shop photo also shows only one side of a garment, on someone else’s body.

## Who it is for

- **Shopper:** wants to see a garment on a figure with their own proportions, from every side.
- **Small clothing seller:** has one phone photo per garment and no 3D files.

## In scope

- A cartoon avatar from a face photo, a full-body photo and a typed height, with every value editable by hand.
- Upper-body garments, dresses and jumpsuits, from a front photo, a back photo or both.
- A complete garment, front and back, shown on an avatar that turns.

## Out of scope

- Realistic pictures of real people in new clothes. A tool like that can be misused to undress people, so the output stays a clothed cartoon.
- Exact size advice. The fit is tight, regular or loose, not a measurement.
- Trousers, skirts, shoes and accessories as garments to try on.
- Selling. The training photos are licensed for research only.

## How it fits together

```mermaid
flowchart TD
  A[Face photo] --> F[Face reader<br>DINOv2 with its own add-on]
  B[Full-body photo and height] --> G[Body reader<br>DINOv2 with its own add-on]
  C[Garment photo, one or both sides] --> H[Garment reader<br>DINOv2 with its own add-on]
  F --> N[Avatar numbers in the fixed format]
  G --> N
  H --> T[Try-on diffusion transformer<br>PixArt-Sigma with LoRA]
  T --> P[Complete garment picture<br>768 x 384, front left, back right]
  N --> D[3D code in the browser]
  P --> D
  D --> R[Your avatar wearing the garment]
```

The try-on model never sees your photo. It only completes the garment, so one avatar works for every garment and one garment works for every avatar.

## Requirements

| Requirement | How it is met | State on 24 December 2026 |
| --- | --- | --- |
| Works before any model is trained | Hand controls, plain-background cut-out, mirrored back | Working |
| Every model has a fixed output | One file of rules refuses anything else | Working |
| Avatar looks right for every setting | 3D shapes tested at both ends of every slider | Working |
| Any garment in the format can be worn | Type, sleeves, neck, collar, length and fit change the 3D cut | Working |
| Photos are not stored | Read in memory; avatar and clothes stay in the browser | Working |
| Face and body from photos | Face reader and body reader | Code ready, not trained |
| Garment from a photo of someone wearing it | Garment reader | Code ready, not trained |
| Real-looking back and hidden parts | Try-on diffusion transformer | Code ready, not trained |
| Fit from a size chart in cm | Compare garment and body measurements | Not built |

## Success measures

| Part | Measure on unseen photos | Must beat |
| --- | --- | --- |
| Face reader | Points within 5% of face size, overlap of hair and skin, trait accuracy | Always giving the average answer |
| Body reader | Points within 5% of the photo’s side, overlap of the person | Always giving the average answer |
| Garment reader | Overlap of the cut-out, accuracy of type, sleeves, neck and length | Always giving the average answer |
| Try-on model | Likeness to the real back, colour error | Mirroring the front |

The website turns the try-on model on only if the whole 95% range of its gain over mirroring is above zero.

## Risks

- **The try-on model may not beat mirroring.** Plain garments look the same on both sides, so mirroring is a strong opponent. The website then keeps mirroring.
- **Synthetic faces may not match real ones.** The face points are learned from computer-made faces.
- **It can be slow without a GPU.** The try-on model has 623 million numbers and runs 40 passes per garment.
- **Open jackets appear closed**, because the 3D cut has no open front.

## Left to do

- [ ] Train the four models and add their zips to the `weights` folder
- [ ] Fill the results table in the [interview guide](INTERVIEW.md)
- [ ] Test with real photos of several people
- [ ] Add the size chart

# Real-world test photos

Matched test sets for quick end-to-end testing of Divuze's trained **face**, **body**, and **garment** models.

## Matched people (`faces/` + `bodies/`)

Each face headshot is zoomed and cropped directly from its matching full-body photo, so both belong to the exact same person.

| Person | Face | Full body | Source | License |
| --- | --- | --- | --- | --- |
| Person 1 | `faces/face_1.jpg` | `bodies/body_1.jpg` | Fashionpedia val (row 3) | CC BY 4.0 / Research |
| Person 2 | `faces/face_2.jpg` | `bodies/body_2.jpg` | Fashionpedia val (row 8) | CC BY 4.0 / Research |

## Paired Front + Back garments (`garments/`)

Every quick-test garment includes **both** exact Front and Back photos of the same item (`completed_by: "photos"`). Clicking any garment auto-fills both the **Front** and **Back** boxes in the UI.

| Label | Front | Back | Source |
| --- | --- | --- | --- |
| Kite tee (F+B) | `garment_1_kite_tee_front.jpg` | `garment_1_kite_tee_back.jpg` | Built-in `avatar/samples/` |
| Tank top (F+B) | `garment_2_tank_top_front.jpg` | `garment_2_tank_top_back.jpg` | `wargoninnovation/clothingdatasetsecondhand` (`2022_09_23_08_56_29`) |
| Lace top (F+B) | `garment_3_lace_top_front.jpg` | `garment_3_lace_top_back.jpg` | `wargoninnovation/clothingdatasetsecondhand` (`2022_10_03_08_48_05`) |
| Floral dress (F+B) | `garment_4_floral_dress_front.jpg` | `garment_4_floral_dress_back.jpg` | `wargoninnovation/clothingdatasetsecondhand` (white & blue floral dress) |

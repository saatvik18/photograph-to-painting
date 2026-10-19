# Sample images

Test photos for trying the app. They are all in this folder, so you can drag any of them straight onto
the upload area (or click *browse* and pick one here).

## Real photos from Wikimedia Commons (about 1920 px wide)

| File | What it tests | Licence |
|---|---|---|
| `portrait_kutia_kondh_woman.jpg` | Face, eyes, smile, jewellery, fine facial detail | CC BY-SA 4.0 |
| `portrait_bearded_man_bw.jpg` | Black-and-white portrait, beard and hair texture | CC0 |
| `street_old_man_newspaper.jpg` | Person in a scene, newspaper text, hard sunlight | CC BY-SA 4.0 |
| `landscape_lagangarbh_cottage.jpg` | Sky, clouds, mountain, grass, a small building | CC BY-SA 4.0 |
| `flower_tropaeolum_closeup.jpg` | Flower petals, veins, water droplets | CC BY-SA 4.0 |
| `fine_edges_urdaneta_bridge.jpg` | Thin cables, straight edges, reflections | CC0 |
| `fine_edges_kampen_bridge.jpg` | Small structures, railings, towers | CC BY-SA 4.0 |

Authors and source links are in [`ATTRIBUTION.md`](ATTRIBUTION.md). If you share paintings made from the
CC BY-SA photos, credit the author.

## Offline photos (generated locally)

| File | Size | What it tests | Source |
|---|---|---|---|
| `portrait_astronaut.jpg` | 512×512 | Face, hair, eyes, a patch with lettering | scikit-image `astronaut` (NASA, public domain) |
| `closeup_cat_fur.jpg` | 451×300 | Fur texture, eyes, whiskers | scikit-image `chelsea` |
| `closeup_coffee_cup.jpg` | 600×400 | Glossy objects, wood grain | scikit-image `coffee` |
| `fine_edges_rocket.jpg` | 640×427 | Thin structures, night sky, lights | scikit-image `rocket` |
| `landscape_cottage_synthetic.png` | 1280×853 | Sky, tree, cottage, fence, textured grass | Synthetic (`tests/synthetic.py`) |

## Suggested first tests

- `portrait_kutia_kondh_woman.jpg`: **Oil Painting** or **Watercolor**, Balanced, Detail 0.7.
- `landscape_lagangarbh_cottage.jpg`: all three styles, Balanced.
- `flower_tropaeolum_closeup.jpg`: **Watercolor** with Paint texture 0.3–0.5.
- `fine_edges_urdaneta_bridge.jpg`: Keep edges sharp 0.9. Compare Detail 0.4 with 0.9; thin cables are a known hard case.
- `portrait_bearded_man_bw.jpg`: tests a grayscale photo.

The automated tests do not use these files; they generate their own images.

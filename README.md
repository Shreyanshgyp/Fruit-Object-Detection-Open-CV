# Task 2 – Finding objects without an object detector

Classical computer vision only (OpenCV + NumPy). No YOLO, no pre-trained detector,
no training data. Finds and labels every apple and orange in one photo.

## Contents
```
find_fruit.py        the whole solution (single file, ~250 lines)
requirements.txt     opencv-python-headless, numpy
input/fruits.png     test photo (5 apples, 5 oranges)
output/fruits_labeled.jpg   final labelled result
output/fruits_mask.png      foreground mask (debug)
output/var_*.png|jpg        simulated dim-light and dark-background tests + results
output/run_log.txt          console output of all runs, incl. per-fruit features
```

## How to run
```
pip install -r requirements.txt
python find_fruit.py input/fruits.png                 # -> input/fruits_labeled.jpg
python find_fruit.py input/fruits.png --features      # print per-fruit features
python find_fruit.py input/fruits.png --debug         # also save the mask
python find_fruit.py photo.jpg --min-sat 0            # for white/grey products
```

## Method: search -> describe -> match

**1. Search (where are candidate regions?)**
No sliding window. The background colour is estimated from the image border; every
pixel whose Lab colour differs from it is foreground (lightness is down-weighted so soft
shadows are ignored; Otsu picks the threshold). Low-saturation pixels are then dropped
to remove remaining shadow, and morphology (open, close, hole-fill) cleans the mask.
Connected components give the candidate blobs. Blobs that contain several touching
fruit are split: a smoothed distance transform gives one peak per round object,
non-max suppression removes duplicate peaks, and each pixel is assigned to the nearest
peak (corrected for radius).

**2. Describe (what does a region look like?)**
Per region: median hue / saturation / value of the blob's eroded core (so edges and
shadow pixels do not vote), area, circularity (4*pi*A/P^2), solidity (area / convex-hull
area) and bounding-box aspect ratio. Hue is shifted by +10 so red does not wrap around
the 0/179 boundary.

**3. Decide (what counts as a match?)**
Rule-based, no training. A region must be round enough (circularity >= 0.6, aspect
0.6-1.6), then its median hue picks the class:

| Class | Shifted hue range | Measured on test photo |
|---|---|---|
| red apple | 0-18 | 10-14 |
| orange | 18-35 | 26-27 |
| green apple | 45-95 | (not in photo) |

## Results (test photo)
| | Ground truth | Found | False positives | Misses |
|---|---|---|---|---|
| apples | 5 | 5 | 0 | 0 |
| oranges | 5 | 5 | 0 | 0 |

Processing time was about 130-200 ms per image at 640 px width on a cloud sandbox CPU
(unoptimised Python; measure on your target device).

Variations (simulated by editing the same photo, not new real photographs):
| Test | Result |
|---|---|
| Dim light (brightness x0.45) | 5 apples, 5 oranges |
| Much darker background | 5 apples, 5 oranges |

These are limited tests. Real dim-light photos add sensor noise and colour shifts that
this simulation does not capture.

## Why it suits an edge device
No model, no weights, no training. Memory is a few image-sized arrays. Every step is a
small array operation (blur, colour conversion, threshold, morphology, distance
transform). It scales down further by lowering the working resolution (--width).

## Limitations
- Needs contrast between objects and background; the background colour is read from the
  image border, so objects must not touch the frame edges.
- Classification depends on colour: objects with similar hue (red apple vs red tomato)
  are confused.
- Splitting assumes roughly round objects with visible centres; a heavily occluded
  object is missed or merged.
- Mask contours leak slightly into shadows at the base of fruit (counts and labels are
  unaffected).
- --min-sat shadow trimming assumes coloured objects; use --min-sat 0 for white or grey
  products, at the cost of shadows being able to merge touching items.
- Hue thresholds are hand-set per product.

## Adapting to a new product tomorrow
1. Take one photo of the new product on the line background.
2. Run with `--features` and read its hue*, saturation, circularity and aspect.
3. Add one line to `RULES` in find_fruit.py (name, label, hue low, hue high) and, if the
   product is not round, relax MIN_CIRCULARITY and the aspect check in `classify`.
4. Re-run and check the count against a manual count.

## Alternative search considered
A multi-scale sliding window with template or histogram matching would handle
non-round products without hand-set shape rules, but costs thousands of window
evaluations per image, which is the main reason it was not chosen for an edge target.

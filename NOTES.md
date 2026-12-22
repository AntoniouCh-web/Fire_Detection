# Fire Detector – Level 1 Notes

Classic OpenCV fire detection (colour + motion, no AI). Phase 3 status: **done**. Phase 4 (confidence & persistence): **started**, the alarm rule works, the per-box score is next.

## Pipeline (`detect.py`)

0. **Motion mask:** resize to 640×360, turn grey, compare with the frame 3 steps back (`cv.absdiff`), threshold, dilate
1. **Colour mask:** BGR → HSV, `cv.inRange`, then CLOSE (join nearby dots) and OPEN (remove specks)
2. **Colour + motion:** keep a whole colour blob if at least 10% of it is moving. Then voting: a pixel stays only if it was fire in 5 of the last 10 masks
3. **Grouping:** blobs that are close together share one box
4. **Box filters:** reject water glitter using edge ratio and density. Accepted boxes are green, rejected ones thin red
5. **Alarm:** `FIRE ALARM` once fire has been seen for about 30 frames. A frame without fire takes 3 off the count instead of resetting it

## Current settings

| Setting | Value | Why |
|---|---|---|
| `LOWER` (H, S, V) | `[4, 55, 200]` | V min high to reject glowing smoke at night; S min low to keep the near-white flame core |
| `UPPER` (H, S, V) | `[35, 255, 255]` | H up to 35 to include yellow flames |
| `CLOSE_KERNEL` | 13×13 | joins the dotted flame line into one blob |
| `OPEN_KERNEL` | 3×3 | gentle, so thin flame lines survive |
| `MIN_AREA` | 500 px | filters leftover noise (e.g. city lights) |
| `MOTION_THRESH` | 15 | brightness change that counts as moving |
| `MOTION_KERNEL` | 5×5 ellipse | grows the moving pixels a little |
| `FRAME_GAP` | 3 | flames change too little between neighbouring frames |
| `MOTION_FRACTION` | 0.10 | a sunset sky is huge and almost still, a flame has moving edges all over |
| `VOTE_FRAMES` / `MIN_VOTES` | 10 / 5 | calms flickering boxes; 8 votes lost real fire |
| `GROUP_KERNEL` | 70×70 ellipse | one fire gets one box instead of several |
| `MAX_EDGE_RATIO` | 2.5 | in the middle of the gap between fire and glitter |
| `MIN_DENSITY` | 0.20 | just under the weakest fire box |
| `ALARM_FRAMES` | 30 | about 1 second at 30 fps |

## Telling fire from water glitter

Two numbers are measured for every box:

- **Edge ratio `r`** = up-down brightness change ÷ left-right change (Sobel). Glitter is horizontal streaks, so `r` is high. Flames go in every direction, so `r` is close to 1.
- **Density `d`** = how much of the blob is really orange in the uncleaned colour mask. Glitter blobs are mostly gaps that CLOSE filled in.

| | `r` | `d` |
|---|---|---|
| Day fire | 1.4 – 1.5 | not measured with the final formula |
| Night fire | 1.1 | 0.25 – 0.71 |
| Water glitter | 2.1 – 4.1 | 0.07 – 0.21 |

Glitter has to get past **both** checks to be called fire. The thresholds come from only a few frames of a few clips, so they may be overfitted.

## Results

| Clip | Phase 2 (colour only) | Now |
|---|---|---|
| day fire | ✅ detected, in several boxes | ✅ detected, whole flame line |
| night fire | ✅ detected, in 2–3 boxes | ✅ detected, 1–2 boxes |
| sunset 1 | ❌ sky, clouds and water | sky gone, water gives green boxes for a split second only |
| sunset 2 | ❌ sun glow + reflection | not retested |
| orange car | ❌ car body | ✅ fine |
| city lights | ✅ passed | not retested |

**Night fire now:** one box over the whole slope.

![Night fire, Phase 3](docs/phase3_night_fire.png)

**Sunset now:** sky ignored, water glitter rejected (red).

![Sunset, Phase 3](docs/phase3_sunset.png)

<details>
<summary>Phase 2 screenshots (colour only), for comparison</summary>

![Daytime fire](docs/daytime_fire.png)

![Night fire](docs/night_fire.png)

![Sunset false alarm](docs/sunset.png)

![Orange car false alarm](docs/orange_car.png)

![City lights (passed)](docs/city_lights.png)

</details>

## What I learned in Phase 3

- **Colour AND motion per pixel doesn't work:** the bright inside of a flame looks the same from frame to frame, so only the edges survived. Checking motion per blob fixed it.
- **Every filter costs something:** stricter voting removed more water but also real flames (precision vs recall).
- **Measure inside the blob, not the box:** a diagonal fire line leaves its box mostly empty, so density per box rejected real fire.

## Known weaknesses

- **Moving camera:** motion detection assumes the camera is still. On a drone everything moves.
- **Water glitter** still slips through for a few frames at a time; the alarm rule is there to absorb it.
- **Very bright smoke** right above the hottest flames can pass the colour check at night.
- **Small distant fires** (e.g. seen from high altitude) get removed by `MIN_AREA` along with noise.
- **Two separate fires close together** share one box.

## Plan for the rest of Phase 4

- Score per box from edge ratio, density and size, shown as `FIRE 0.82`.
- Retest sunset 2 and city lights with the new filters.

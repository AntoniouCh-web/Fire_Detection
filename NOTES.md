# Fire Detector – Level 1 Notes

Classic OpenCV fire detection (colour + motion, no AI). Phase 5 (measuring): **done**. On 13 clips it had never seen, the detector got **precision 0.20 and recall 0.14**. That is the Level 1 baseline that Level 2 has to beat.

## Pipeline (`detect.py`)

Run it with `python detect.py video.mp4`. Add `--no-window` to print only the result.

0. **Motion mask:** resize to 640×360, turn grey, compare with the frame 3 steps back (`cv.absdiff`), threshold, dilate
1. **Colour mask:** BGR → HSV, `cv.inRange`, then CLOSE (join nearby dots) and OPEN (remove specks)
2. **Colour + motion:** keep a whole colour blob if at least 10% of it is moving. Then voting: a pixel stays only if it was fire in 5 of the last 10 masks
3. **Grouping:** blobs that are close together share one box
4. **Box filters:** reject water glitter using edge ratio `r` and density `d` (thin red box)
5. **Score:** every box that is left gets a score from 0 to 1, shown as `FIRE 0.82`. Green = 0.70 or more, counts towards the alarm. Yellow = maybe, doesn't count
6. **Alarm:** `FIRE ALARM` once a green box has been seen for about 30 frames. A frame without fire takes 3 off the count instead of resetting it

## Current settings

The values are in `config.toml`, and `detect.py` reads them when it starts. The names below are the ones used in the code.

| Setting | Value | Why |
|---|---|---|
| `LOWER` (H, S, V) | `[4, 55, 200]` | V min high to reject glowing smoke at night; S min low to keep the near-white flame core |
| `UPPER` (H, S, V) | `[35, 255, 255]` | H up to 35 to include yellow flames |
| `CLOSE_KERNEL` | 13×13 | joins the dotted flame line into one blob |
| `OPEN_KERNEL` | 3×3 | gentle, so thin flame lines survive |
| `MIN_AREA` | 500 px | filters small leftover noise; it does not stop city lights on its own (see Results) |
| `MOTION_THRESH` | 15 | brightness change that counts as moving |
| `MOTION_KERNEL` | 5×5 ellipse | grows the moving pixels a little |
| `FRAME_GAP` | 3 | flames change too little between neighbouring frames |
| `MOTION_FRACTION` | 0.10 | a sunset sky is huge and almost still, a flame has moving edges all over |
| `VOTE_FRAMES` / `MIN_VOTES` | 10 / 5 | calms flickering boxes; 8 votes lost real fire |
| `GROUP_KERNEL` | 70×70 ellipse | one fire gets one box instead of several |
| `MAX_EDGE_RATIO` | 2.5 | in the middle of the gap between fire and glitter |
| `MIN_DENSITY` | 0.20 | just under the weakest fire box |
| `ALARM_FRAMES` | 30 | about 1 second at 30 fps |
| `MIN_CONFIDENCE` | 0.70 | above the best false box (0.57), just under the weakest night fire box (0.72) |

## Telling fire from water glitter

Two numbers are measured for every box:

- **Edge ratio `r`** = up-down brightness change ÷ left-right change (Sobel). Glitter is horizontal streaks, so `r` is high. Flames go in every direction, so `r` is close to 1.
- **Density `d`** = how much of the blob is really orange in the uncleaned colour mask. Glitter blobs are mostly gaps that CLOSE filled in.

| | `r` | `d` |
|---|---|---|
| Day fire (Day1, Day2) | 1.13 – 1.50 | 0.64 – 0.86 |
| Night fire | 0.86 – 1.16 | 0.21 – 0.81 |
| Water glitter | 2.1 – 4.1 | 0.07 – 0.21 |

Glitter has to get past **both** checks to be called fire. The thresholds come from only a few frames of a few clips, so they may be overfitted.

## The score

`confidence = 0.6 * s_edges + 0.2 * s_density + 0.2 * s_size`

Each part is squeezed into 0..1 by `clamp01`:

| Part | 0 | 1 | Weight |
|---|---|---|---|
| `s_edges` | `r` = 2.5 or more | `r` = 1 or less | 0.6 |
| `s_density` | nothing orange | 60% orange or more | 0.2 |
| `s_size` | no pixels | 5000 pixels or more | 0.2 |

Edges weigh most because they separate sunsets from fire best. The sunset 2 blob is big and very orange (`d` about 0.84), so density and size both call it fire. Only its `r` (about 2.25) gives it away.

## Results on the 8 tuning clips

The settings were chosen on these clips, so this table is too kind. The honest score is in the next section. All 8 clips, played from start to finish. The scores are for boxes that passed the `r` and `d` filters; "typical" is the median.

| Clip | Should alarm | Result | Score min – max | Typical |
|---|---|---|---|---|
| Day1 | yes | ✅ alarm from frame 33 | 0.80 – 0.88 | 0.85 |
| Day2 | yes | ✅ alarm from frame 33 | 0.90 – 0.95 | 0.92 |
| DayLotsSmoke | yes | ✅ alarm from frame 33 | 0.54 – 0.93 | 0.78 |
| Night | yes | ✅ alarm from frame 33 | 0.72 – 0.99 | 0.92 |
| OrangeCar | no | ✅ no alarm | no boxes | – |
| CityLights | no | ✅ no alarm | 0.11 – 0.57 | 0.20 |
| Sunset1 | no | ✅ no alarm | 0.14 – 0.31 | 0.20 |
| Sunset2 | no | ✅ no alarm | 0.48 – 0.56 | 0.50 |

**Before the minimum score, two of these were false alarms.** (An earlier version of these notes said city lights passed. That was wrong.)

- **CityLights:** alarm on 346 frames. The camera pans, so the lights count as moving: the blobs that got past the motion filter were typically 67% moving. The boxes only just passed the other filters too (typical `r` 2.31, `d` 0.28).
- **Sunset2:** alarm on 11 frames. The sky and its reflection join into one big blob. It sits right at the 10% motion limit (typically 9% moving, up to 20%), so it sometimes gets through, and its `r` (2.25) and `d` (0.84) both pass.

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

## Results on 13 unseen clips (Phase 5)

Measured with `evaluate.py`. The clips are in `Fire_Clips/test/fire` and `Fire_Clips/test/no_fire`, and the folder name is the right answer. No settings were changed after seeing the results.

| Clip | Fire? | Alarm at | Best score | Result |
|---|---|---|---|---|
| burning field | yes | – | 0.00 | ❌ missed |
| campfire | yes | – | 0.59 | ❌ missed |
| distant wildfire | yes | frame 593 | 0.76 | ✅ found, about 25 s in |
| drone fire | yes | – | 0.80 | ❌ missed |
| drone fire2 | yes | – | 0.00 | ❌ missed |
| forest fire | yes | – | 0.80 | ❌ missed |
| wildfire night | yes | – | 0.63 | ❌ missed |
| autumn leaves wind | no | frame 33 | 0.89 | ❌ false alarm |
| city night aerial | no | frame 33 | 0.89 | ❌ false alarm |
| orange jacket walking | no | – | 0.89 | ✅ quiet (just: the high boxes didn't last) |
| sunset clouds | no | frame 33 | 0.99 | ❌ false alarm |
| sunset ocean waves | no | – | 0.00 | ✅ quiet |
| traffic night headlights | no | frame 241 | 0.82 | ❌ false alarm |

| | Alarm | Quiet |
|---|---|---|
| **Fire** | 1 | 6 |
| **No fire** | 4 | 2 |

- **Precision** = 1 / (1 + 4) = **0.20**
- **Recall** = 1 / (1 + 6) = **0.14**

### Why fires were missed

| Clip | What dropped it |
|---|---|
| forest fire, drone fire2 | **Too small.** The flame is a thin line of about 90–380 px and `MIN_AREA` is 500. In drone fire2, OPEN also erases the line. |
| wildfire night | **Too small and too slow.** It splits into blobs of about 500 px, and brightness changes by only 3–4 in 3 frames (`MOTION_THRESH` is 15). |
| burning field | **Too small and too slow.** About 220–250 px in broken pieces, 0–3% moving. The only big blob was the sun and sky. |
| drone fire | **Too little motion.** The colour is right (91% in range), but the blob is typically 5% moving and the limit is 10%. |
| campfire | **Score too low.** Found in 99% of frames, but `r` is about 2.1, so it scores about 0.45. The clip is portrait and gets squashed to 640×360, which may be raising `r` (not tested). |

Many flame pixels are also darker than the V minimum of 200: 45% in campfire, 53% in distant wildfire, 68% in wildfire night.

### Why there were false alarms

| Clip | What got the green box |
|---|---|
| autumn leaves wind | Orange and yellow leaves, moving with the wind and the camera. One box over the whole frame. |
| city night aerial | Warm street lights and the crowd around a concert stage. |
| sunset clouds | Bright gaps between the clouds. It's a time-lapse, so they move fast. |
| traffic night headlights | A pale car and a patch of road lit by headlights. |

**The main reason is the edge score.** `r` was designed to spot water glitter. A value near 1 only means "no horizontal streaks", and that is true for leaves (1.06) and city lights (1.14) just as much as for flames. It is 60% of the score, so anything with a mixed texture gets most of the points for free. No value of `MIN_CONFIDENCE` fixes this, because the false alarms score higher (0.82–0.99) than any real fire (0.80 at most).

## What I learned

- **Colour AND motion per pixel doesn't work:** the bright inside of a flame looks the same from frame to frame, so only the edges survived. Checking motion per blob fixed it.
- **Every filter costs something:** stricter voting removed more water but also real flames (precision vs recall).
- **Measure inside the blob, not the box:** a diagonal fire line leaves its box mostly empty, so density per box rejected real fire.
- **Yes/no filters treat barely passing like passing easily:** city lights and sunset 2 only just got through, but counted as much as a real fire. A score keeps that difference.
- **8 out of 8 on the tuning clips meant very little:** on new clips the same code found 1 fire out of 7. That is overfitting.
- **"Not glitter" is not the same as "fire":** a check built to remove one kind of false alarm says nothing about the others.

## Known weaknesses

- **Moving camera:** motion detection assumes the camera is still. On a drone everything moves, so the motion filter becomes useless (this is what happened with CityLights). Idea: cancel out the camera's own motion first.
- **Tuned on the test clips:** all thresholds and weights were chosen on these same 8 clips, and it shows: see the results on unseen clips.
- **Smoky fire can score low:** some DayLotsSmoke boxes score 0.54, lower than the best false box (0.57). The alarm still works there because enough other boxes score above 0.70.
- **Water glitter** still gets past the box filters now and then (7 boxes in Sunset1), but it scores 0.31 at most, so it never counts towards the alarm.
- **Very bright smoke** right above the hottest flames can pass the colour check at night.
- **Small distant fires** (e.g. seen from high altitude) get removed by `MIN_AREA` along with noise. This was the most common reason for a miss in Phase 5.
- **Settings count frames, not seconds:** 3 frames is 0.125 s at 24 fps but 0.05 s at 60 fps, so the motion check behaves differently from video to video.
- **Two separate fires close together** share one box.

## Ideas for later

- Measure flicker over time instead of only edge direction: flames flicker irregularly, lamps and leaves mostly don't.
- Cancel out the camera's own motion before looking for moving blobs.
- Work at a higher resolution, so small distant fires are more than a few hundred pixels.
- Measure time in seconds instead of frames.
- Any improved version needs **new** unseen clips. These 13 have now been studied, so they can only be used for tuning.

Backup idea if sunsets come back: require the motion to be spread over the blob. Split into 20×20 px squares, only about 21% of Sunset2's blob has any motion, against 73% or more for a typical blob in the fire clips.

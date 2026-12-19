# Fire Detector – Level 1 Notes

Classic OpenCV fire detection (colour only, no AI). Phase 2 status: **working colour detector**.

## Pipeline (`detect.py`)

1. Resize frame to 640×360
2. Convert BGR → HSV, `cv.inRange` → fire-colour mask
3. Clean the mask: CLOSE (join nearby dots) then OPEN (remove specks)
4. `findContours` → skip blobs smaller than `MIN_AREA` → draw box + `FIRE` label

## Current settings

| Setting | Value | Why |
|---|---|---|
| `LOWER` (H, S, V) | `[4, 55, 200]` | V min high to reject glowing smoke at night; S min low to keep the near-white flame core |
| `UPPER` (H, S, V) | `[35, 255, 255]` | H up to 35 to include yellow flames |
| `CLOSE_KERNEL` | 13×13 | joins the dotted flame line into one blob |
| `OPEN_KERNEL` | 3×3 | gentle, so thin flame lines survive |
| `MIN_AREA` | 500 px | filters leftover noise (e.g. city lights) |

## Results on fire clips

**Daytime grass fire:** clean stripe along the flame line, grey smoke ignored (low saturation).

![Daytime fire](docs/daytime_fire.png)

**Night forest fire:** flame line and burning trees detected, glowing smoke mostly rejected by high V min. One fire sometimes splits into 2–3 boxes when gaps open between blobs.

![Night fire](docs/night_fire.png)

## False alarms (tricky clips)

| Clip | What triggered | Size | Moves? | Notes |
|---|---|---|---|---|
| sunset 1 | orange sky band, lit clouds, water reflection | huge | barely / water ripples | colour is identical to fire |
| sunset 2 | sun glow + reflection | huge | barely / water ripples | the sun itself is a hole in the mask (too white) |
| city lights | — | — | — | ✅ passed, `MIN_AREA` filtered all specks |
| orange car | car body | medium | **yes, rigidly** | motion alone won't reject it |

![Sunset false alarm](docs/sunset.png)

![Orange car false alarm](docs/orange_car.png)

![City lights (passed)](docs/city_lights.png)

## Known weaknesses

- **Colour alone can't tell fire from sunsets** — same hue, saturation and brightness.
- **Very bright smoke** right above the hottest flames can pass the colour check at night.
- **Small distant fires** (e.g. seen from high altitude) get removed by `MIN_AREA` along with noise.
- **One fire → several boxes** when the mask splits into separate blobs (possible fix: merge nearby boxes).
- **Shape filtering is not an option:** sunset blobs are long flat bands, but so is a real grass-fire line.

## Plan for Phase 3

- Motion check to remove still things (sky, clouds, sunset glow).
- Flicker check (shape changing in place) to remove rigid movers like the car.
- Water reflections ripple and flicker too — likely needs persistence checks in Phase 4.

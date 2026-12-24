# Fire Detector – Level 1 (classic OpenCV)

Finds fire in video using only colour, motion and edges. No AI.

![The detector running on a fire clip](docs/demo.gif)

*A night fire. This is one of the 8 clips I used to choose the settings; results on new clips are below.*

**This is the Level 1 baseline.** I built it to learn how detection works and to find out how far simple rules can go. Then I tested it on videos it had never seen, to get an honest score. Level 2 will use a trained model and has to beat that score on new clips.

It is the first step towards a larger goal: a drone swarm that spots wildfires early.

## How it works

Each frame goes through these steps:

1. **Motion:** compare the frame with an earlier one to see what changed.
2. **Colour:** keep pixels in the fire colour range (HSV).
3. **Combine:** keep a coloured area only if enough of it is moving.
4. **Vote:** a pixel must look like fire in 5 of the last 10 frames.
5. **Filter:** reject water glitter by its horizontal streaks and its gaps.
6. **Score:** give each box a confidence from 0 to 1.
7. **Alarm:** `FIRE ALARM` goes off after about 30 frames of confident fire, so a single flash doesn't trigger it.

## Results

| Test | Correct clips | Precision | Recall |
|---|---|---|---|
| 8 clips used to choose the settings | 8 of 8 | 1.00 | 1.00 |
| **13 new clips (7 fire, 6 no fire)** | **3 of 13** | **0.20** | **0.14** |

Precision: how many alarms were real fires. Recall: how many fires set off the alarm.

The second row is the real result. The first one only shows that the settings fit the clips they were chosen on, which is overfitting. I didn't change any settings after seeing the new clips.

**What went wrong:**

- **Missed fires:** most were small or far away (thin flame lines of 90–380 pixels, below the 500-pixel minimum) or changed too little between frames to count as moving.
- **False alarms:** autumn leaves, city lights, fast clouds at sunset and car headlights. They are orange or yellow and they move, just like fire.
- **Main cause:** the biggest part of the score measures edge direction. It rejects water glitter well, but leaves and city lights pass it as easily as flames do.

Changing the minimum score can't fix this, because on these clips the false alarms score higher than the real fires. The full tables and analysis are in [NOTES.md](NOTES.md).

## Run it

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python detect.py path/to/video.mp4
```

On Windows, use `py` if `python` isn't found. Press **space** to pause and **q** to quit.

| Command | What it does |
|---|---|
| `python detect.py video.mp4 --no-window` | prints the result without opening windows |
| `python hsv_tuner.py` | sliders for finding a colour range (first set `path` at the top of the file to your own video) |
| `python evaluate.py` | tests every clip in `Fire_Clips/test/fire` and `Fire_Clips/test/no_fire`, then prints precision and recall (put your own `.mp4` clips there first) |

The detection settings are in [`config.toml`](config.toml). The video clips are not in the repository.

## Known weaknesses

- Small or distant fires
- Moving cameras, because everything in the picture then counts as motion
- Orange or yellow things that move, such as leaves and lights
- Fires hidden by smoke: it looks for flames only

## What's next

- **Level 2:** a trained model, compared with this baseline on new clips
- Smoke detection
- Cancelling out the camera's own movement, for use on a drone

## Credits

Test and demo videos from [Pexels](https://www.pexels.com).

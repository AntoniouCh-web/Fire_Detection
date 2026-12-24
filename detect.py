import cv2 as cv
import numpy as np
from collections import deque
import tomllib
from pathlib import Path
import argparse

def clamp01(value):
    return max(0.0, min(1.0, value))   # force into the range 0..1


# --- Settings: the values live in config.toml ---
CONFIG_PATH = Path(__file__).with_name("config.toml")
with open(CONFIG_PATH, "rb") as f:
    cfg = tomllib.load(f)


def ellipse(size):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


LOWER = np.array(cfg["colour"]["lower"])
UPPER = np.array(cfg["colour"]["upper"])
MIN_AREA = cfg["colour"]["min_area"]
CLOSE_KERNEL = np.ones((cfg["colour"]["close_size"], cfg["colour"]["close_size"]), np.uint8)
OPEN_KERNEL = np.ones((cfg["colour"]["open_size"], cfg["colour"]["open_size"]), np.uint8)

MOTION_THRESH = cfg["motion"]["threshold"]
MOTION_KERNEL = ellipse(cfg["motion"]["grow_size"])
FRAME_GAP = cfg["motion"]["frame_gap"]
MOTION_FRACTION = cfg["motion"]["min_fraction"]

VOTE_FRAMES = cfg["voting"]["frames"]
MIN_VOTES = cfg["voting"]["min_votes"]

GROUP_KERNEL = ellipse(cfg["boxes"]["group_size"])
MAX_EDGE_RATIO = cfg["boxes"]["max_edge_ratio"]
MIN_DENSITY = cfg["boxes"]["min_density"]

ALARM_FRAMES = cfg["alarm"]["frames"]
MIN_CONFIDENCE = cfg["alarm"]["min_confidence"]

def run(path, show=True):
    cap = cv.VideoCapture(path)

    count = 0
    alarm_frame = None   # frame where the alarm first went off (None = never)
    best_score = 0.0     # highest confidence of any box in the clip

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open {path}")

    history = deque(maxlen=FRAME_GAP + 1)     # last few grey frames, history[0] is the oldest
    mask_history = deque(maxlen=VOTE_FRAMES)  # last few fire masks, for voting
    fire_streak = 0                           # grows while fire is seen, shrinks when it isn't

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv.resize(frame, (640, 360))  # Smaller frame = faster processing

        # 0. Motion mask: white where the brightness changed since FRAME_GAP frames ago
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray = cv.GaussianBlur(gray, (5, 5), 0)  # soften camera noise

        history.append(gray)
        if len(history) < FRAME_GAP + 1:  # not enough frames saved yet
            continue

        diff = cv.absdiff(gray, history[0])
        _, motion = cv.threshold(diff, MOTION_THRESH, 255, cv.THRESH_BINARY)
        motion = cv.dilate(motion, MOTION_KERNEL)

        # 1. Colour mask: white where the pixel is fire-coloured
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        raw_colour = cv.inRange(hsv, LOWER, UPPER)  # kept uncleaned for the density check in step 4
        colour_mask = cv.morphologyEx(raw_colour, cv.MORPH_CLOSE, CLOSE_KERNEL)
        colour_mask = cv.morphologyEx(colour_mask, cv.MORPH_OPEN, OPEN_KERNEL)

        # 2. Keep only the colour blobs that are moving enough
        mask = np.zeros_like(colour_mask)   # start with an all-black image
        blobs, _ = cv.findContours(colour_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for blob in blobs:
            if cv.contourArea(blob) < MIN_AREA:
                continue
            blob_mask = np.zeros_like(colour_mask)
            cv.drawContours(blob_mask, [blob], -1, 255, cv.FILLED)   # paint just this blob white
            total = cv.countNonZero(blob_mask)
            moving = cv.countNonZero(cv.bitwise_and(blob_mask, motion))
            if moving / total > MOTION_FRACTION:
                cv.drawContours(mask, [blob], -1, 255, cv.FILLED)    # keep the whole blob

        # Voting: a pixel only stays if it was fire in enough of the recent masks
        mask_history.append(mask // 255)
        votes = sum(mask_history)
        mask = ((votes >= MIN_VOTES) * 255).astype(np.uint8)

        # 3. Group nearby blobs: a fat copy of the mask, used only to decide what belongs together
        groups = cv.dilate(mask, GROUP_KERNEL)
        contours, _ = cv.findContours(groups, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        # 4. For each group, box the REAL fire pixels inside it
        fire_found = False
        for contour in contours:
            gx, gy, gw, gh = cv.boundingRect(contour)
            roi = mask[gy:gy + gh, gx:gx + gw]       # cut that rectangle out of the real mask
            if cv.countNonZero(roi) > MIN_AREA:
                x, y, w, h = cv.boundingRect(roi)    # tight box around the white pixels
                x, y = x + gx, y + gy                # roi coordinates -> frame coordinates

                # Density: how much of the blob is really orange (glitter is mostly gaps)
                blob_area = mask[y:y + h, x:x + w]          # the blob(s) in this box
                box_colour = raw_colour[y:y + h, x:x + w]
                orange_in_blob = cv.bitwise_and(box_colour, blob_area)
                density = cv.countNonZero(orange_in_blob) / cv.countNonZero(blob_area)

                # Edge ratio: up-down change / left-right change (glitter is horizontal streaks)
                box_gray = gray[y:y + h, x:x + w]
                sob_x = cv.Sobel(box_gray, cv.CV_32F, 1, 0)   # change going left-right
                sob_y = cv.Sobel(box_gray, cv.CV_32F, 0, 1)   # change going up-down
                ratio = np.abs(sob_y).sum() / (np.abs(sob_x).sum() + 1e-6)

                cv.putText(frame, f"d={density:.2f} r={ratio:.1f}", (x, y + h + 15),
                        cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

                if ratio > MAX_EDGE_RATIO or density < MIN_DENSITY:  # rejected: thin red box
                    cv.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 1)
                    continue

                s_edges = clamp01((MAX_EDGE_RATIO - ratio) / (MAX_EDGE_RATIO - 1.0))   # r=1 -> 1, r=2.5 -> 0
                s_density = clamp01(density / 0.6)                                     # 60% orange or more -> 1
                s_size = clamp01(cv.countNonZero(roi) / 5000)                          # 5000+ pixels -> 1
                confidence = 0.6 * s_edges + 0.2 * s_density + 0.2 * s_size   # edges count most: they separate sunsets from fire best

                best_score = max(best_score, confidence)

                sure = confidence >= MIN_CONFIDENCE
                colour = (0, 255, 0) if sure else (0, 255, 255)   # green = sure, yellow = maybe
                cv.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                cv.putText(frame, f"FIRE {confidence:.2f}", (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
                if sure:
                    fire_found = True

        # 5. Alarm: only trust fire that persists
        if fire_found:
            fire_streak += 1
        else:
            fire_streak = max(0, fire_streak - 3)  # forgive short gaps

        if fire_streak >= ALARM_FRAMES:
            if alarm_frame is None:
                alarm_frame = count   # remember only the first time
            cv.putText(frame, "FIRE ALARM", (200, 40), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv.rectangle(frame, (0, 0), (639, 359), (0, 0, 255), 4)   # red border round the frame

        # --- Display ---
        cv.putText(frame, f"Frame: {count}", (25, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        count += 1

        if show:
            cv.imshow("Video", frame)
            cv.imshow("Mask", mask)  # what the detector "sees"
            cv.imshow("Motion", motion)
            cv.imshow("Colour mask", colour_mask)

            key = cv.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' '):
                cv.waitKey(0)  # Pause until any key is pressed

    cap.release()
    if show:
        cv.destroyAllWindows()
    return alarm_frame, best_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect fire in a video (classic OpenCV, Level 1)")
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--no-window", action="store_true", help="don't open windows, only print the result")
    args = parser.parse_args()

    if not Path(args.video).is_file():
        parser.error(f"no such file: {args.video}")

    alarm_frame, best_score = run(args.video, show=not args.no_window)

    if alarm_frame is None:
        print(f"No alarm (best score {best_score:.2f})")
    else:
        print(f"FIRE ALARM at frame {alarm_frame} (best score {best_score:.2f})")
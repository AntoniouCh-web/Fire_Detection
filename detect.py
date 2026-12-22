import cv2 as cv
import sys
import numpy as np
from collections import deque


def clamp01(value):
    return max(0.0, min(1.0, value))   # force into the range 0..1


# --- Settings ---
LOWER = np.array([4, 55, 200])    # H, S, V minimums (from hsv_tuner)
UPPER = np.array([35, 255, 255])  # H, S, V maximums (from hsv_tuner)
MIN_AREA = 500                    # Minimum blob size in pixels to count as fire
CLOSE_KERNEL = np.ones((13, 13), np.uint8)  # big brush: join nearby dots into blobs
OPEN_KERNEL = np.ones((3, 3), np.uint8)    # small brush: remove tiny specks
MOTION_THRESH = 15  # how much a pixel's brightness must change to count as moving
MOTION_KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))  # grows the moving pixels a little
FRAME_GAP = 3     # compare with the frame this many steps back
VOTE_FRAMES = 10  # how many recent masks to remember
MIN_VOTES = 5     # a pixel must be fire in at least this many of them
GROUP_KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (70, 70))  # blobs closer than ~70 px share a box
MOTION_FRACTION = 0.10   # keep a colour blob if at least 10% of it is moving
MAX_EDGE_RATIO = 2.5   # boxes with more up-down than left-right edges than this are water glitter, not fire
MIN_DENSITY = 0.20   # how much of a blob must really be orange (night fire 0.25-0.71, water glitter 0.07-0.21)
ALARM_FRAMES = 30    # frames of fire needed before the alarm goes off (~1 s)
MIN_CONFIDENCE = 0.70   # only boxes scoring at least this count towards the alarm

path = "Fire_Clips/OrangeCar.mp4"
cap = cv.VideoCapture(path)

count = 0

if not cap.isOpened():
    print("Could not open video file")
    sys.exit()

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
        cv.putText(frame, "FIRE ALARM", (200, 40), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv.rectangle(frame, (0, 0), (639, 359), (0, 0, 255), 4)   # red border round the frame

    # --- Display ---
    cv.putText(frame, f"Frame: {count}", (25, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    count += 1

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
cv.destroyAllWindows()
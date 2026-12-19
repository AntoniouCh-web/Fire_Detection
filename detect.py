import cv2 as cv
import sys
import numpy as np


# --- Settings ---
LOWER = np.array([4, 55, 200])    # H, S, V minimums (from hsv_tuner)
UPPER = np.array([35, 255, 255])  # H, S, V maximums (from hsv_tuner) - test on other clips, H range is narrow
MIN_AREA = 500                    # Minimum blob size in pixels to count as fire
CLOSE_KERNEL = np.ones((13, 13), np.uint8)  # "Brush" used to clean the mask
OPEN_KERNEL = np.ones((3, 3), np.uint8)   # "Brush" used to clean the mask

path = r"Fire_Clips\Day1.mp4"
cap = cv.VideoCapture(path)

count = 0

if not cap.isOpened():
    print("Could not open video file")
    sys.exit()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv.resize(frame, (640, 360))  # Smaller frame = faster processing

    # 1. Colour mask: white where the pixel is fire-coloured
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, LOWER, UPPER)

    raw = mask.copy()

    # 2. Clean the mask
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, CLOSE_KERNEL)  # fill small black holes
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, OPEN_KERNEL)   # remove small white specks
    

    # 3. Find the blobs
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    # 4. Filter small blobs, draw a box + label on the rest
    for contour in contours:
        if cv.contourArea(contour) > MIN_AREA:
            x, y, w, h = cv.boundingRect(contour)
            cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv.putText(frame, "FIRE", (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv.putText(frame, f"Frame: {count}", (25, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    count += 1

    cv.imshow("Video", frame)
    cv.imshow("Mask", mask)  # what the detector "sees"
    cv.imshow("Raw mask", raw)

    key = cv.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' '):
        cv.waitKey(0)  # Pause until any key is pressed

cap.release()
cv.destroyAllWindows()
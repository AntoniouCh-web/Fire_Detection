import cv2 as cv
import numpy as np

path = r"Fire_Clips\Day1.mp4"
cap = cv.VideoCapture(path)


def nothing(x):
    pass  # trackbars need a function to call when moved; we don't need one


# Window with 6 sliders: name, window, starting value, max value, callback
cv.namedWindow("controls")
cv.createTrackbar("H min", "controls", 0, 179, nothing)
cv.createTrackbar("H max", "controls", 35, 179, nothing)
cv.createTrackbar("S min", "controls", 100, 255, nothing)
cv.createTrackbar("S max", "controls", 255, 255, nothing)
cv.createTrackbar("V min", "controls", 150, 255, nothing)
cv.createTrackbar("V max", "controls", 255, 255, nothing)

paused = False

while True:
    if not paused:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv.CAP_PROP_POS_FRAMES, 0)  # video ended -> jump back to start
            continue
        h, w = frame.shape[:2]
        frame = cv.resize(frame, (640, int(h * 640 / w)), interpolation=cv.INTER_AREA)

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # Read the current slider positions
    h_min = cv.getTrackbarPos("H min", "controls")
    h_max = cv.getTrackbarPos("H max", "controls")
    s_min = cv.getTrackbarPos("S min", "controls")
    s_max = cv.getTrackbarPos("S max", "controls")
    v_min = cv.getTrackbarPos("V min", "controls")
    v_max = cv.getTrackbarPos("V max", "controls")

    lower = np.array([h_min, s_min, v_min])
    upper = np.array([h_max, s_max, v_max])

    # White where the pixel is inside the range, black everywhere else
    mask = cv.inRange(hsv, lower, upper)

    # Keep only the original pixels where the mask is white
    result = cv.bitwise_and(frame, frame, mask=mask)

    cv.imshow("frame", frame)
    cv.imshow("mask", mask)
    cv.imshow("result", result)

    key = cv.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' '):
        paused = not paused  # space toggles pause

cap.release()
cv.destroyAllWindows()

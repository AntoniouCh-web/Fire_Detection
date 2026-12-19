import cv2 as cv
import sys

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

    frame = cv.resize(frame, (640, 360))  # Resize the frame to a smaller size for faster processing

    #hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    cv.putText(frame, f"Frame: {count}", (25, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    count+= 1



 
    
    cv.imshow("Video", frame)
    #cv.imshow("HSV", hsv)

    key = cv.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' '):
        cv.waitKey(0)  # Wait indefinitely until a key is pressed

cap.release()
cv.destroyAllWindows()

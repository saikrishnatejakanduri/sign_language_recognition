
import cv2

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera could not open")
    exit()

print("Live webcam started. Press Q to close.")

while True:
    success, frame = camera.read()

    if not success:
        print("Frame capture failed")
        break

    cv2.imshow("Live Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Camera closed.")

import cv2
import numpy as np

class CameraManager:
    # wrapper do cv2 odpowiedzialny za odbieranie kamery też do usunięcia albo rozbudowania, jeszcze nwm
    def __init__(self, camera_id):
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("nie udało się otworzyć kamery")

    def get_frame(self,desire_heigth = 1600, horizontal_flip: bool = False):
        # biedze następną klatke i odwraca jeżeli trzeba
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("nie można odebrać frame z kamery")

        h, w = frame.shape[:2]
        target_h = desire_heigth
        target_w = int(w * (target_h / h))

        frame = cv2.resize(frame, (target_w, target_h))

        if horizontal_flip:
            frame = cv2.flip(frame, 1)

        return frame

    def destroy(self):
        self.cap.release()

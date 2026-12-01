import cv2
import numpy as np
from skimage.feature import match_template 
from skimage.filters import threshold_otsu
from skimage.io import imread
from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
from skimage.morphology import closing, disk
from time import sleep

class camera_manager:
    def __init__(self, camera_id):
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("nie udało się otworzyć kamery")

    def get_frame(self, horizontal_flip:bool = False):
        ret, frame = self.cap.read()
        if horizontal_flip:
            frame = cv2.flip(frame, 1)
        
        if not ret:
            raise RuntimeError("nie można odebrać frame z kamery")
        return frame

    def destroy(self):
        self.cap.release()


class window_renderer:
    def __init__(self, window_name: str = "jan"):
        self.window_name = window_name
    
    def render_window(self, frame):
        cv2.imshow(self.window_name, frame)
        return cv2.waitKey(1) & 0xFF

    def destroy_windows(self):
        cv2.destroyAllWindows()




if __name__ == "__main__":
    cm = camera_manager("src/bj_vid.webm")
    wr = window_renderer()
    while True:
        frame = cm.get_frame()
        frame = cv2.rectangle(frame, (75,265), (300,400), color=(0,0,255))
        
        players_cards_frame = frame[265:400,75:300]
        players_cards_frame = cv2.cvtColor(players_cards_frame, cv2.COLOR_BGR2GRAY)
        players_cards_frame = ((players_cards_frame < threshold_otsu(players_cards_frame)) * 255).astype(np.uint8)        
        players_cards_frame = closing(players_cards_frame)
    
        
        
        lbl = label(players_cards_frame)
        regions = regionprops(lbl)
        for reg in regions:
            print(reg)
        
        sleep(1/30)
        key = wr.render_window(players_cards_frame)
        if key in (ord('q'), ord('Q'), 27):
            break
        
        
        
    cm.destroy()    
    wr.destroy_windows()
    

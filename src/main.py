import cv2
import numpy as np
from skimage.feature import match_template 
from skimage.filters import threshold_otsu
from skimage.io import imread
from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
from skimage.morphology import closing, disk, opening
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
    #cm = camera_manager("src/ss.png")
    wr = window_renderer('player')
    stats_rend = window_renderer('stats')
    comparable_images = [ cv2.resize(cv2.imread(f'src/{let}.png', flags=cv2.IMREAD_GRAYSCALE),(50,75)) for let in ['4','k']]
    
    while True:
     #   frame = cm.get_frame()
        #frame = cv2.rectangle(frame, (75,265), (300,400), color=(0,0,255))
        #players_cards_frame = frame[265:400,75:300]
        players_cards_frame = cv2.imread("src/ss.png")
        players_cards_frame = cv2.cvtColor(players_cards_frame, cv2.COLOR_BGR2GRAY)
        players_cards_frame = ((players_cards_frame < threshold_otsu(players_cards_frame)) * 255).astype(np.uint8)        
        players_cards_frame = closing(players_cards_frame)
        stats_screen = np.zeros((500,1000,3))
        
        lbl = label(players_cards_frame)
        regions = regionprops(lbl)
        regions = [reg for reg in regions if reg.area > 80 and reg.area < 300]
        
        
        
        max_compabality = 1
        im_to_show = np.zeros((1,1))
        for idx, reg in enumerate(regions):
            min_row, min_col, max_row, max_col = reg.bbox
            cv2.putText(stats_screen, f'id: {idx}, area: {reg.area}', (30, 15 *idx), fontFace=1, fontScale=1, color=(255,0,0))
            print(reg.bbox)
            print(players_cards_frame.shape)
            mini_bbox = cv2.resize(players_cards_frame[min_row:max_row, min_col:max_col], (50,75))
            #cv2.imwrite(f'img_{idx}.png',players_cards_frame[min_row:max_row, min_col:max_col])
            template = comparable_images[0]
            mini_u8 = (mini_bbox > 0).astype(np.uint8) * 255
            mini_resized = cv2.resize(mini_u8, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_NEAREST)
            diffrence = np.mean(np.logical_xor(mini_resized > 127, template > 127))
        
            compabality = diffrence
            print(compabality)
            if compabality < max_compabality:
                max_compabality = compabality
                im_to_show = mini_bbox.copy()
        
        
        sleep(1/30)
        key = wr.render_window(template)
        stats_rend.render_window(im_to_show)
        
        if key in (ord('q'), ord('Q'), 27):
            break
        
        
        
    #cm.destroy()    
    wr.destroy_windows()
    

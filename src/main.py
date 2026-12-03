import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing
from time import sleep


class camera_manager:
    def __init__(self, camera_id):
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("nie udało się otworzyć kamery")

    def get_frame(self, horizontal_flip: bool = False):
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("nie można odebrać frame z kamery")
        if horizontal_flip:
            frame = cv2.flip(frame, 1)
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
    wr = window_renderer("player")
    stats_rend = window_renderer("stats")
    vid = camera_manager('src/bj_vid.webm')
    cards_names = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]

    templates = {}
    for let in cards_names:
        img = cv2.imread(f"src/normalized_cards/{let}.png", flags=cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Missing template: src/normalized_cards/{let}.png")
        img_resized = cv2.resize(img, (50, 75), interpolation=cv2.INTER_NEAREST)
        templates[let] = img_resized > 127



    open_pair_windows = set()
    running = True
    while True:
        if running:
            src_frame = vid.get_frame()
        gray = cv2.cvtColor(src_frame, cv2.COLOR_BGR2GRAY)
        binary = ((gray < threshold_otsu(gray)) * 255).astype(np.uint8)
        binary = closing(binary)

        lbl = label(binary)
        regions = [reg for reg in regionprops(lbl) if 80 < reg.area < 300]

        current_pair_windows = set()
        match_idx = 0

        for reg in regions:
            min_row, min_col, max_row, max_col = reg.bbox
            mini_bbox = cv2.resize(
                binary[min_row:max_row, min_col:max_col],
                (50, 75),
                interpolation=cv2.INTER_NEAREST,
            )
            bbox_mask = mini_bbox > 127

            min_error = 1.0
            matched_name = None
            matched_mask = None

            for name, tmpl_mask in templates.items():
                error = np.mean(np.logical_xor(bbox_mask, tmpl_mask))
                if error < min_error:
                    min_error = error
                    matched_name = name
                    matched_mask = tmpl_mask

            if min_error <= 0.2 and matched_mask is not None:
                tmpl_img = (matched_mask * 255).astype(np.uint8)
                template_h, template_w = tmpl_img.shape  # (75, 50)

                glued_im = np.zeros((100, 130), dtype=np.uint8)
                glued_im[5 : 5 + template_h, 5 : 5 + template_w] = mini_bbox
                offset_w = template_w + 15
                glued_im[5 : 5 + template_h, offset_w : offset_w + template_w] = tmpl_img

                cv2.putText(
                    glued_im,
                    f"{matched_name} ({min_error:.2f})",
                    (5, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    255,
                    1,
                )

                win_name = f"para_{match_idx}"
                cv2.imshow(win_name, glued_im)
                current_pair_windows.add(win_name)
                match_idx += 1

        for stale_win in open_pair_windows - current_pair_windows:
            cv2.destroyWindow(stale_win)
        open_pair_windows = current_pair_windows

        sleep(1 / 30)
        key = wr.render_window(src_frame)
        stats_rend.render_window(binary)
        if key in (ord('p'), ord('P')):
            running = not running
        
        if key in (ord("q"), ord("Q"), 27):
            break

    wr.destroy_windows()
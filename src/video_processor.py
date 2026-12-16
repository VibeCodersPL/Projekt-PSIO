import cv2
import numpy as np
from skimage.filters import threshold_otsu, try_all_threshold, threshold_minimum
from skimage.measure import label, regionprops
from skimage.morphology import closing, opening
from skimage.exposure import adjust_log
import matplotlib.pyplot as plt
class VideoProcessor:
    # przetwarzarka obrazu
    
    @classmethod
    def generate_templates(cls, name_list):
        templates = {}
        templates_shape = (300,550)
        templates['shape'] = (300,550)
        for let in name_list:
            img = cv2.imread(f"src/normalized_cards/{let}.png", flags=cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Missing template: src/normalized_cards/{let}.png")
            img_resized = cv2.resize(img, templates_shape, interpolation=cv2.INTER_NEAREST)
            templates[let] = img_resized > 127
        return templates

    @staticmethod
    def _is_binary(frame):
        return frame.ndim == 2 and (frame.dtype == bool or np.all((frame == 0) | (frame == 255)))
    
    @classmethod
    def convert_to_binary(cls, image: np.ndarray, thresholding = True , threshold=None, max_threshold=170):
        '''
            Max threshold - cuts threshold to max_threshold value - only wehen threshold parameter is not used
        '''
        if image.ndim >3 or image.ndim <2:
            raise Exception("input is not an image")
        
        
        temp_frame: np.ndarray
        temp_frame = image if cls._is_binary(image) else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if thresholding:
            if threshold is None:
                thresh = min(threshold_minimum(temp_frame), max_threshold)
            else:
                thresh = threshold
                
            temp_frame = ((temp_frame > thresh) * 255).astype(np.uint8)

        return temp_frame
    
    @classmethod
    def get_regions_from_binary(cls, binary_image: np.ndarray):
        if not cls._is_binary(binary_image):
            raise Exception('Image is not binary')
        
        labels = label(binary_image, connectivity=2)
        regions = regionprops(labels)
        return regions

    @classmethod
    def detect_card_in_frame(cls, card_frame: np.ndarray, templates: dict, error_thresh: float = 0.25):
        def match_top_left_corner(img: np.ndarray):
            card_h, card_w = img.shape[:2]
            card_area = card_h * card_w
            regions = cls.get_regions_from_binary(img)

            # 1. Wąski obszar wyłącznie w lewym górnym rogu (odcina oczka ze środka karty)
            corner_regs = []
            for reg in regions:
                if not (card_area * 0.0008 < reg.area < card_area * 0.035):
                    continue
                r1, c1, r2, c2 = reg.bbox
                if r1 <= 2 or c1 <= 2:
                    continue
                if reg.centroid[0] > card_h * 0.28 or reg.centroid[1] > card_w * 0.28:
                    continue
                corner_regs.append(reg)

            if not corner_regs:
                return (1.0, None, None, None)

            # Sortujemy od samej góry — najwyższy obiekt to ZAWSZE wartość (nie symbol koloru)
            corner_regs.sort(key=lambda r: r.bbox[0])
            top_reg = corner_regs[0]
            r1, c1, r2, c2 = top_reg.bbox

            # 2. Sklejanie '1' i '0' dla dziesiątki, jeśli leżą obok siebie na tej samej wysokości
            for other in corner_regs[1:]:
                or1, oc1, or2, oc2 = other.bbox
                same_row = abs(or1 - r1) <= 10 and abs(or2 - r2) <= 10
                horiz_gap = max(0, max(c1, oc1) - min(c2, oc2))
                if same_row and horiz_gap <= 14:
                    r1 = min(r1, or1)
                    c1 = min(c1, oc1)
                    r2 = max(r2, or2)
                    c2 = max(c2, oc2)
                    break

            # 3. Dopasowujemy TYLKO najwyższy znak — nigdy nie spadamy na symbol koloru pod nim
            templates_shape = templates.get('shape')
            region_frame = img[r1:r2, c1:c2]
            resized_region_frame = cv2.resize(
                region_frame, templates_shape, interpolation=cv2.INTER_LINEAR
            )
            frame_mask = resized_region_frame > 127

            min_error = 1.0
            matched_name = None
            matched_mask = None

            for name, tmpl_mask in templates.items():
                if name == 'shape':
                    continue
                error = float(np.mean(np.logical_xor(frame_mask, tmpl_mask)))
                if error < min_error:
                    min_error = error
                    if error <= error_thresh:
                        matched_name = name
                        matched_mask = tmpl_mask

            return (min_error, matched_name, matched_mask, resized_region_frame)

        # 4. Sprawdzamy lewy górny róg; jeśli brak dopasowania, sprawdzamy kartę obróconą o 180°
        res = match_top_left_corner(card_frame)
        if res[2] is not None:
            return res

        rotated_card = cv2.rotate(card_frame, cv2.ROTATE_180)
        res_rot = match_top_left_corner(rotated_card)
        if res_rot[2] is not None:
            return res_rot

        return res if res[0] <= res_rot[0] else res_rot

    @classmethod
    def build_card_with_match_view(
        cls,
        card_frame: np.ndarray,
        detected_glyph: np.ndarray | None,
        matched_mask: np.ndarray | None,
        matched_name: str | None,
        error: float,
    ) -> np.ndarray:
        """
        Łączy wyprostowaną kartę z panelem po prawej stronie pokazującym:
        - mały wycinek znaku wykrytego na karcie ('Wykryty'),
        - mały szablon, który wygrał dopasowanie ('Template').
        """
        card_h, card_w = card_frame.shape[:2]
        panel_w = 115
        canvas = np.zeros((max(card_h, 260), card_w + panel_w), dtype=np.uint8)
        canvas[:card_h, :card_w] = card_frame

        if detected_glyph is None or matched_mask is None:
            cv2.putText(
                canvas,
                "Brak",
                (card_w + 25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                255,
                1,
            )
            return canvas

        glyph_img = cv2.resize(detected_glyph, (50, 75), interpolation=cv2.INTER_NEAREST)
        tmpl_img = cv2.resize((matched_mask * 255).astype(np.uint8), (50, 75), interpolation=cv2.INTER_NEAREST)

        x_box = card_w + 32
        y_detected = 28
        y_template = 135

        # 1. Wykryty wycinek z karty
        cv2.putText(canvas, "Wykryty", (card_w + 22, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 255, 1)
        canvas[y_detected : y_detected + 75, x_box : x_box + 50] = glyph_img
        cv2.rectangle(canvas, (x_box - 1, y_detected - 1), (x_box + 50, y_detected + 75), 255, 1)

        # 2. Dopasowany szablon (Template)
        cv2.putText(canvas, "Template", (card_w + 18, 127), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 255, 1)
        canvas[y_template : y_template + 75, x_box : x_box + 50] = tmpl_img
        cv2.rectangle(canvas, (x_box - 1, y_template - 1), (x_box + 50, y_template + 75), 255, 1)

        # 3. Nazwa dopasowanej karty i błąd
        cv2.putText(
            canvas,
            f"{matched_name} ({error:.2f})",
            (card_w + 12, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            255,
            1,
        )

        return canvas
    
    @classmethod
    def extract_upright_cards(
        cls,
        frame: np.ndarray,
        card_width: int = 200,
        card_height: int = 300,
        min_card_area: int = 1500,
        max_card_area: int = 45000,
    ) -> list[np.ndarray]:
        """
        Wykrywa wszystkie karty na wycinku/klatce obrazu, rozdziela karty leżące blisko siebie,
        prostuje każdą z nich do pionowego prostokąta i zwraca jako obraz binarny
        (255 = symbole/cyfry, 0 = tło karty), gotowy do rozpoznawania.
        """
        def order_card_corners(points: np.ndarray) -> np.ndarray:
            ordered = np.zeros((4, 2), dtype=np.float32)

            coordinate_sums = points.sum(axis=1)
            ordered[0] = points[np.argmin(coordinate_sums)]
            ordered[2] = points[np.argmax(coordinate_sums)]

            coordinate_diffs = np.diff(points, axis=1)
            ordered[1] = points[np.argmin(coordinate_diffs)]
            ordered[3] = points[np.argmax(coordinate_diffs)]

            top_width = np.linalg.norm(ordered[1] - ordered[0])
            left_height = np.linalg.norm(ordered[3] - ordered[0])

            if top_width > left_height:
                ordered = np.roll(ordered, 1, axis=0)

            return ordered

        if frame is None or frame.size == 0:
            return []

        pad = 12
        padded_frame = cv2.copyMakeBorder(
            frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
        )

        if cls._is_binary(padded_frame):
            gray_frame = padded_frame.astype(np.uint8)
            separated_binary = gray_frame
        else:
            gray_frame = (
                cv2.cvtColor(padded_frame, cv2.COLOR_BGR2GRAY)
                if padded_frame.ndim == 3
                else padded_frame
            )

            blurred_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)

            otsu_val, _ = cv2.threshold(
                blurred_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            _, otsu_binary = cv2.threshold(
                blurred_frame, max(175, otsu_val), 255, cv2.THRESH_BINARY
            )

            seam_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
            blackhat = cv2.morphologyEx(blurred_frame, cv2.MORPH_BLACKHAT, seam_kernel)
            _, dark_seams = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)

            cards_without_seams = cv2.bitwise_and(
                otsu_binary, cv2.bitwise_not(dark_seams)
            )

            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            separated_binary = cv2.morphologyEx(
                cards_without_seams, cv2.MORPH_CLOSE, open_kernel
            )

        contours, _ = cv2.findContours(
            separated_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        destination_points = np.array(
            [
                [0, 0],
                [card_width - 1, 0],
                [card_width - 1, card_height - 1],
                [0, card_height - 1],
            ],
            dtype=np.float32,
        )

        upright_cards = []

        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if not (min_card_area <= contour_area <= max_card_area):
                continue

            rotated_rect = cv2.minAreaRect(contour)
            rect_width, rect_height = rotated_rect[1]
            if rect_width == 0 or rect_height == 0:
                continue

            aspect_ratio = max(rect_width, rect_height) / min(rect_width, rect_height)
            if not (1.15 <= aspect_ratio <= 2.1):
                continue

            approx = cv2.approxPolyDP(
                contour, 0.02 * cv2.arcLength(contour, True), True
            )
            if len(approx) == 4 and cv2.isContourConvex(approx):
                raw_points = approx.reshape(4, 2)
            else:
                raw_points = cv2.boxPoints(rotated_rect)

            source_points = order_card_corners(raw_points)

            transform_matrix = cv2.getPerspectiveTransform(
                source_points, destination_points
            )
            warped_gray = cv2.warpPerspective(
                gray_frame, transform_matrix, (card_width, card_height)
            )

            _, warped_binary = cv2.threshold(
                warped_gray, 175, 255, cv2.THRESH_BINARY_INV
            )

            # Wyzerowanie zewnętrznej obwódki tła stołu bez zmiany rozmiaru karty
            trim = 4
            warped_binary[:trim, :] = 0
            warped_binary[-trim:, :] = 0
            warped_binary[:, :trim] = 0
            warped_binary[:, -trim:] = 0

            upright_cards.append(warped_binary)

        return upright_cards


    @classmethod
    def detect_game_zones(cls, frame: np.ndarray,cut_borders = None, min_card_area: int = 1500, split_gap: int = 40):
        '''
        frame - binary frame or 
        cur_border -> ((top and bottom),(left and right)) or (top, bottom, left, right) % of image to cut value 1-100
        '''
        def merge_bboxes(bboxes):
            if not bboxes:
                return None
            min_r = min(b[0] for b in bboxes)
            min_c = min(b[1] for b in bboxes)
            max_r = max(b[2] for b in bboxes)
            max_c = max(b[3] for b in bboxes)
            return (min_r, min_c, max_r, max_c)
        
        
        cards_mask = frame if cls._is_binary(frame) else cls.convert_to_binary(frame)
        
        h, w = cards_mask.shape            
        cards_mask = closing(cards_mask)
        if cut_borders is not None:
            if len(cut_borders) == 2:
                top_bottom, left_right = cut_borders
                top = bottom = top_bottom
                left = right = left_right
            elif len(cut_borders) == 4:
                top, bottom, left, right = cut_borders
            else:
                raise ValueError("cut_borders must be a tuple of 2 or 4 values")

            if any(not (1 <= val <= 100) for val in (top, bottom, left, right)):
                raise ValueError("cut_borders percentages must be in range 1-100")

            cards_mask[: int(h * (top / 100)), :] = 0
            cards_mask[int(h * (1 - bottom / 100)) :, :] = 0
            cards_mask[:, : int(w * (left / 100))] = 0
            cards_mask[:, int(w * (1 - right / 100)) :] = 0


        regions = cls.get_regions_from_binary(cards_mask)
        card_regions = [reg for reg in regions if reg.area >= min_card_area]

        mid_y = frame.shape[0] // 2
        dealer_bboxes = []
        player_bboxes = []

        for reg in card_regions:
            if reg.centroid[0] < mid_y:
                dealer_bboxes.append(reg.bbox)
            else:
                player_bboxes.append(reg.bbox)



        dealer_zone = merge_bboxes(dealer_bboxes)
        player_zone = merge_bboxes(player_bboxes)

        split_zones = None
        if player_bboxes:
            player_bboxes.sort(key=lambda b: b[1])
            groups = [[player_bboxes[0]]]

            for bbox in player_bboxes[1:]:
                current_group_max_col = max(b[3] for b in groups[-1])
                if bbox[1] - current_group_max_col > split_gap:
                    groups.append([bbox])
                else:
                    groups[-1].append(bbox)

            split_zones = tuple(merge_bboxes(g) for g in groups)

        return (dealer_zone, player_zone, split_zones)

    @classmethod
    def draw_predefined_rectangle(cls, image, bbox, color_type='R'):
        color = (255,255,255)
        if color_type == 'R':
            color = (0,0,255)
        elif color_type == 'G':
            color = (0,255,0)
        elif color_type == 'B':
            color = (255,0,0)
        
        min_x, min_y,max_x,max_y = bbox
        cv2.rectangle(image, (min_y,min_x),(max_y,max_x), color,2)    

    @classmethod
    def crop_with_bbox(cls, image,bbox):
        min_row, min_col, max_row, max_col = bbox
        return image[min_row:max_row, min_col:max_col]
    

if __name__ == '__main__':
    vp = VideoProcessor
    image = cv2.imread('src/videos-photos/ss2.png')
    image = cv2.resize(image, (720, 1280))
    og_image = image.copy()

    binary_mask = vp.convert_to_binary(image, thresholding=True, max_threshold=170)
    dealer_zone, player_zone, split_zones = vp.detect_game_zones(binary_mask)
    print(dealer_zone, player_zone, split_zones)

    dealer_cards = []
    if dealer_zone is not None:
        dealer_cards = vp.extract_upright_cards(vp.crop_with_bbox(og_image, dealer_zone))        
        vp.draw_predefined_rectangle(og_image, dealer_zone, 'B')
        
        
    split_zones_cards = []
    if split_zones is not None:
        split_zones_cards = [
            vp.extract_upright_cards(vp.crop_with_bbox(og_image, zone))
            for zone in split_zones
        ]
        for reg in split_zones:
            vp.draw_predefined_rectangle(og_image, reg, 'G')

    print(f"Karty krupiera: {len(dealer_cards)}, Ręce gracza: {[len(h) for h in split_zones_cards]}")

    cv2.imshow('image', og_image)
    cv2.moveWindow('image', 100, 100)
    cv2.waitKey(0)
import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing

class VideoProcessor:
    # przetwarzarka obrazu
    def __init__(self):
        pass

    def convert_to_binary(self, frame: np.ndarray, threshold=None):
        temp_frame: np.ndarray
        if frame.ndim == 3:
            temp_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            temp_frame = frame

        if threshold is None:
            thresh = max(threshold_otsu(temp_frame), 170)
        else:
            thresh = threshold

        binary = ((temp_frame < thresh) * 255).astype(np.uint8)
        # binary = closing(binary)

        return binary

    def get_regions_from_binary(self, binary_frame: np.ndarray):
        labels = label(binary_frame, connectivity=1)
        regions = regionprops(labels)
        return regions

    def detect_card_in_frame(self, card_frame: np.ndarray, templates: dict, error_thresh: float):
        card_h, card_w = card_frame.shape[:2]
        card_area = card_h * card_w

        regions = self.get_regions_from_binary(card_frame)

        candidate_regions = []
        for reg in regions:
            if not (card_area * 0.001 < reg.area < card_area * 0.04):
                continue
            # Szukamy wyłącznie w lewej górnej części wyprostowanej karty
            if reg.centroid[0] > card_h * 0.45 or reg.centroid[1] > card_w * 0.40:
                continue

            r1, c1, r2, c2 = reg.bbox
            if r1 == 0 or c1 == 0:
                continue

            candidate_regions.append(reg)

        # Sortujemy od góry do dołu — wartość karty leży wyżej niż symbol koloru
        candidate_regions.sort(key=lambda r: r.bbox[0])

        best_error = 1.0
        for reg in candidate_regions:
            r1, c1, r2, c2 = reg.bbox
            region_frame = card_frame[r1:r2, c1:c2]

            resized_region_frame = cv2.resize(
                region_frame,
                (50, 75),
                interpolation=cv2.INTER_LINEAR,
            )
            frame_mask = resized_region_frame > 127

            min_error = 1.0
            matched_name = None
            matched_mask = None

            for name, tmpl_mask in templates.items():
                error = np.mean(np.logical_xor(frame_mask, tmpl_mask))
                if error < min_error:
                    min_error = error
                    if error <= error_thresh:
                        matched_name = name
                        matched_mask = tmpl_mask

            if min_error < best_error:
                best_error = min_error

            if matched_mask is not None:
                return (min_error, matched_name, matched_mask, resized_region_frame)

        return (best_error, None, None, None)

    def build_card_with_match_view(
        self,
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

    def generate_templates(self, name_list):
        templates = {}
        for let in name_list:
            img = cv2.imread(f"src/normalized_cards/{let}.png", flags=cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Missing template: src/normalized_cards/{let}.png")
            img_resized = cv2.resize(img, (50, 75), interpolation=cv2.INTER_NEAREST)
            templates[let] = img_resized > 127
        return templates

    def generate_matched_pair_window(
        self,
        mini_bbox_frame: np.ndarray,
        matched_mask: np.ndarray,
        matched_name: str,
        error: float,
        match_idx: int,
    ) -> str:
        tmpl_img = (matched_mask * 255).astype(np.uint8)
        template_h, template_w = tmpl_img.shape

        connected_image = np.zeros((template_h + 35, template_w * 2 + 25), dtype=np.uint8)
        bbox_h, bbox_w = mini_bbox_frame.shape[:2]
        connected_image[5 : 5 + bbox_h, 5 : 5 + bbox_w] = mini_bbox_frame

        offset_w = template_w + 15
        connected_image[5 : 5 + template_h, offset_w : offset_w + template_w] = tmpl_img

        cv2.putText(
            connected_image,
            f"{matched_name} ({error:.2f})",
            (5, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            255,
            1,
        )

        pair_window_name = f"para_{match_idx}"
        return (pair_window_name, connected_image)

    def order_card_corners(self, points: np.ndarray) -> np.ndarray:
        """
        Porządkuje 4 wierzchołki prostokąta karty w stałej kolejności:
        [lewy-górny, prawy-górny, prawy-dolny, lewy-dolny]
        oraz wymusza pionową orientację (portret).
        """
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

    def extract_upright_cards(
        self, frame: np.ndarray, card_width: int = 200, card_height: int = 300
    ) -> list[np.ndarray]:
        """
        Wykrywa wszystkie karty na klatce obrazu, rozdziela karty leżące blisko siebie,
        prostuje każdą z nich do pionowego prostokąta i zwraca jako obraz binarny
        (255 = symbole/cyfry, 0 = tło karty), gotowy do rozpoznawania.
        """
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)

        _, otsu_binary = cv2.threshold(
            blurred_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        seam_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        blackhat = cv2.morphologyEx(blurred_frame, cv2.MORPH_BLACKHAT, seam_kernel)
        _, dark_seams = cv2.threshold(blackhat, 20, 255, cv2.THRESH_BINARY)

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

        frame_area = frame.shape[0] * frame.shape[1]
        upright_cards = []

        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if contour_area < frame_area * 0.01 or contour_area > frame_area * 0.25:
                continue

            rotated_rect = cv2.minAreaRect(contour)
            rect_width, rect_height = rotated_rect[1]
            if rect_width == 0 or rect_height == 0:
                continue

            aspect_ratio = max(rect_width, rect_height) / min(rect_width, rect_height)
            if not (1.25 <= aspect_ratio <= 1.65):
                continue

            box_points = cv2.boxPoints(rotated_rect)
            source_points = self.order_card_corners(box_points)

            transform_matrix = cv2.getPerspectiveTransform(
                source_points, destination_points
            )
            warped_gray = cv2.warpPerspective(
                gray_frame, transform_matrix, (card_width, card_height)
            )
            warped_binary = self.convert_to_binary(warped_gray)
            upright_cards.append(warped_binary)

        return upright_cards

    @classmethod
    def _merge_bboxes(cls, bboxes):
        if not bboxes:
            return None
        min_r = min(b[0] for b in bboxes)
        min_c = min(b[1] for b in bboxes)
        max_r = max(b[2] for b in bboxes)
        max_c = max(b[3] for b in bboxes)
        return (min_r, min_c, max_r, max_c)

    def detect_game_zones(self, frame: np.ndarray, min_card_area: int = 1500, split_gap: int = 40):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape

        thresh = max(threshold_otsu(gray), 185)
        cards_mask = ((gray > thresh) * 255).astype(np.uint8)
        cards_mask = closing(cards_mask)

        cards_mask[int(h * 0.90) :, :] = 0
        cards_mask[: int(h * 0.12), : int(w * 0.20)] = 0
        cards_mask[: int(h * 0.12), int(w * 0.80) :] = 0

        regions = self.get_regions_from_binary(cards_mask)
        card_regions = [reg for reg in regions if reg.area >= min_card_area]

        mid_y = frame.shape[0] // 2
        dealer_bboxes = []
        player_bboxes = []

        for reg in card_regions:
            if reg.centroid[0] < mid_y:
                dealer_bboxes.append(reg.bbox)
            else:
                player_bboxes.append(reg.bbox)

        dealer_zone = self._merge_bboxes(dealer_bboxes)
        player_zone = self._merge_bboxes(player_bboxes)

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

            split_zones = tuple(self._merge_bboxes(g) for g in groups)

        return (dealer_zone, (player_zone, split_zones))

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing
import time
from game.game import Game, Card, GameState, calculate_hand_value
class camera_manager:
    #wrapper do cv2 odpowiedzialny za odbieranie kamery też do usunięcia albo rozbudowania, jeszcze nwm
    def __init__(self, camera_id):
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("nie udało się otworzyć kamery")

    def get_frame(self, horizontal_flip: bool = False):
        #biedze następną klatke i odwraca jeżeli trzeba
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("nie można odebrać frame z kamery")
        if horizontal_flip:
            frame = cv2.flip(frame, 1)
        return frame

    def destroy(self):
        self.cap.release()

class window_renderer:
    #wrapper do cv2 pójdzie do usunięcia, albo rozbudowania, jeszcze nwm
    def __init__(self, window_name: str = "jan"):
        self.window_name = window_name

    def render_window(self, frame):
        #wyświetla okienko o zadanej nazwie i pobiera przycisk
        cv2.imshow(self.window_name, frame)
        return cv2.waitKey(1) & 0xFF

    def destroy_windows(self):
        cv2.destroyAllWindows()

class video_processor:
    #przetwarzarka obrazu 
    def __init__(self):
        pass

    def convert_to_binary(self, frame: np.ndarray, threshold = None):
        temp_frame:np.ndarray
        if frame.ndim == 3:
            temp_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            temp_frame = frame
            
        if threshold is None:
            thresh = max(threshold_otsu(temp_frame),170)
        else:
            thresh = threshold
            
        binary = ((temp_frame < thresh) * 255).astype(np.uint8)
        #binary = closing(binary)
        
        return binary

    def get_regions_from_binary(self, binary_frame: np.ndarray):
        labels = label(binary_frame, connectivity=1)
        regions = regionprops(labels)
        return regions

    def detect_card_in_frame(self, card_frame: np.ndarray, templates: dict, error_thresh: float):
        # TODO: wykrywanie 10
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

            reg_h = r2 - r1
            reg_w = max(1, c2 - c1)
            aspect_ratio = reg_h / reg_w
            if 0.85 <= aspect_ratio <= 2.6:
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
                return (min_error, matched_name, matched_mask)

        return (best_error, None, None)
        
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

            connected_image = np.zeros((template_h+35, template_w*2+25), dtype=np.uint8)
            # connected_image[5 : 5 + template_h, 5 : 5 + template_w] = mini_bbox_frame -- zakomentowane bo mi nie działa :(

            bbox_h, bbox_w = mini_bbox_frame.shape[:2]
            connected_image[5 : 5 + bbox_h, 5 : 5 + bbox_w] = mini_bbox_frame # dodalam nowe zeby mi dzialalo - prawdopodobnie bedzie do wywalenia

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

        Argumenty:
            points: Tablica numpy o kształcie (4, 2) zawierająca współrzędne (x, y) rogów karty.

        Zwraca:
            Uporządkowaną tablicę numpy (4, 2) typu float32 gotową do transformacji perspektywicznej.
        """
        ordered = np.zeros((4, 2), dtype=np.float32)

        # Lewy-górny róg ma najmniejszą sumę współrzędnych (x + y),
        # a prawy-dolny róg ma największą sumę (x + y).
        coordinate_sums = points.sum(axis=1)
        ordered[0] = points[np.argmin(coordinate_sums)]
        ordered[2] = points[np.argmax(coordinate_sums)]

        # Prawy-górny róg ma najmniejszą różnicę (y - x),
        # a lewy-dolny róg ma największą różnicę (y - x).
        coordinate_diffs = np.diff(points, axis=1)
        ordered[1] = points[np.argmin(coordinate_diffs)]
        ordered[3] = points[np.argmax(coordinate_diffs)]

        # Obliczamy szerokość (górna krawędź) i wysokość (lewa krawędź) wykrytej karty.
        top_width = np.linalg.norm(ordered[1] - ordered[0])
        left_height = np.linalg.norm(ordered[3] - ordered[0])

        # Jeśli karta leży poziomo (szerokość > wysokość), przesuwamy cyklicznie listę rogów o 1 miejsce.
        # Dzięki temu warpPerspective obróci kartę o 90 stopni i ustawi ją pionowo.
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
        # 1. Konwersja do skali szarości i lekkie rozmycie w celu redukcji szumu i drobnych wzorów tła.
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)

        # 2. Globalne progowanie Otsu oddziela jasne karty (białe) od ciemniejszego tła (czarne).
        _, otsu_binary = cv2.threshold(
            blurred_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # 3. Operacja Black-Hat wykrywa wąskie ciemne szczeliny między kartami stykającymi się bokami.
        # Jeśli bardzo bliskie karty nadal się sklejają, można zmniejszyć próg z 20 na np. 15.
        seam_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        blackhat = cv2.morphologyEx(blurred_frame, cv2.MORPH_BLACKHAT, seam_kernel)
        _, dark_seams = cv2.threshold(blackhat, 20, 255, cv2.THRESH_BINARY)

        # Wycinamy wykryte ciemne szczeliny z maski kart, aby sąsiednie karty nie zlewały się w jeden obiekt.
        cards_without_seams = cv2.bitwise_and(
            otsu_binary, cv2.bitwise_not(dark_seams)
        )


        separated_binary = cards_without_seams
        # 4. Otwarcie morfologiczne (erozja -> dylatacja) poszerza przerwy między kartami i usuwa drobny szum.
        # open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        # separated_binary = cv2.morphologyEx(
        #     cards_without_seams, cv2.MORPH_OPEN, open_kernel
        # )
        
        

        # 5. Szukamy wyłącznie zewnętrznych konturów (symbole wewnątrz kart są ignorowane).
        contours, _ = cv2.findContours(
            separated_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Docelowe współrzędne narożników dla wyprostowanej, pionowej karty.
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
            # Odrzucamy obiekty zbyt małe (szum tła) oraz zbyt duże (np. cały stół).
            contour_area = cv2.contourArea(contour)
            if contour_area < frame_area * 0.01 or contour_area > frame_area * 0.25:
                continue

            # Dopasowujemy najmniejszy obrócony prostokąt do konturu karty.
            rotated_rect = cv2.minAreaRect(contour)
            rect_width, rect_height = rotated_rect[1]
            if rect_width == 0 or rect_height == 0:
                continue

            # Sprawdzamy proporcje boków - standardowa karta ma stosunek długości do szerokości ok. 1.4.
            # Pozwala to odrzucić przypadkowe prostokątne śmieci lub złączone pod kątem obiekty.
            aspect_ratio = max(rect_width, rect_height) / min(rect_width, rect_height)
            if not (1.25 <= aspect_ratio <= 1.65):
                continue

            # Pobieramy 4 rogi wykrytej karty, sortujemy je i wymuszamy pion.
            box_points = cv2.boxPoints(rotated_rect)
            source_points = self.order_card_corners(box_points)

            # Prostujemy kartę w skali szarości i binaryzujemy przez convert_to_binary
            # (symbole = 255, tło karty = 0 — dokładnie tak jak w szablonach).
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
    def _merge_bboxes(self, bboxes):
        # laczenie bboxow w liste
        if not bboxes:
            return None
        min_r = min(b[0] for b in bboxes)
        min_c = min(b[1] for b in bboxes)
        max_r = max(b[2] for b in bboxes)
        max_c = max(b[3] for b in bboxes)
        return (min_r, min_c, max_r, max_c)

    def detect_game_zones(self, frame: np.ndarray, min_card_area: int = 1500, split_gap: int = 40):
        # Zwraca (pole_krupier, (pole_gracz, pola_split))
        # pole_krupier, pole_gracz, pole_split to bboxy, jesli ktores pole zostanie niewykryte do bedzie None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape

        #jasne karty na ciemnym tle - odwrotnosc convert_to_binary
        thresh = max(threshold_otsu(gray), 185)
        cards_mask = ((gray > thresh) * 255).astype(np.uint8)
        cards_mask = closing(cards_mask)

        cards_mask[int(h * 0.72):, :] = 0
        cards_mask[:int(h * 0.12), :int(w * 0.20)] = 0
        cards_mask[:int(h * 0.12), int(w * 0.80):] = 0

        regions = self.get_regions_from_binary(cards_mask)
        card_regions = [reg for reg in regions if reg.area >= min_card_area] # odfiltrowanie szumu i malych obiektow po powierzchni

        mid_y = frame.shape[0] // 2 # gora krupier, dol gracz
        dealer_bboxes = []
        player_bboxes = []

        # podzial wykrytych kart na strone krupiera i gracza po srodku Y
        for reg in card_regions:
            if reg.centroid[0] < mid_y:
                dealer_bboxes.append(reg.bbox)
            else:
                player_bboxes.append(reg.bbox)

        # polaczenie wszystkich kart danej strony w jedno duze pole
        dealer_zone = self._merge_bboxes(dealer_bboxes)
        player_zone = self._merge_bboxes(player_bboxes)

        # split u gracza
        split_zones = None
        if len(player_bboxes) >= 2:
            player_bboxes.sort(key=lambda b: b[1])
            groups = [[player_bboxes[0]]] # pierwsza karta zaczyna pierwsza grupe

            for bbox in player_bboxes[1:]:
                current_group_max_col = max(b[3] for b in groups[-1])
                if bbox[1] - current_group_max_col > split_gap:
                    groups.append([bbox])  # duża przerwa -> jest split
                else:
                    groups[-1].append(bbox)

            # jak wyszly minimum 2 grupy to zamieniamy kazda na osobny bbox
            if len(groups) >= 2:
                split_zones = tuple(self._merge_bboxes(g) for g in groups)
        else:
            split_zones = (player_zone,)
        
        
        return (dealer_zone, (player_zone, split_zones))

class Application:
    def __init__(self, camera_source, recording_fps_count):
        self.RECORDING_FPS_COUNT = recording_fps_count
        self.vid = camera_manager(camera_source)
        self.video_processor = video_processor()
        self.CARD_NAMES = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
        self.open_pair_windows = set()
        self.templates = self.video_processor.generate_templates(self.CARD_NAMES)
        self.running = True
        self.paused = False
        self.test_frame = None
        self.test_mode = False
        self.game = Game()
        


    def apply_test_mode(self, test_frame_name: str = "src/karty_po_splicie.jpg"):
        img = cv2.imread(filename=test_frame_name)
        if img is None:
            raise FileNotFoundError(f"Brak pliku: {test_frame_name}")
        h, w = img.shape[:2]
        target_w = 800
        target_h = int(h * (target_w / w))
        self.test_frame = cv2.resize(img, (target_w, target_h))
        self.test_mode = True

    @staticmethod
    def _crop_with_padding(frame: np.ndarray, zone, pad: int = 8) -> np.ndarray:
        h, w = frame.shape[:2]
        min_r, min_c, max_r, max_c = zone
        r1 = max(0, min_r - pad)
        c1 = max(0, min_c - pad)
        r2 = min(h, max_r + pad)
        c2 = min(w, max_c + pad)
        return frame[r1:r2, c1:c2]

    def run(self):
        frame_interval = 1.0 / self.RECORDING_FPS_COUNT
        last_tick = time.time() - frame_interval

        try:
            while self.running:
                now = time.time()

                if not self.paused and (now - last_tick) >= frame_interval:
                    last_tick = now

                    if self.test_mode:
                        clean_frame = self.test_frame.copy()
                    else:
                        try:
                            clean_frame = self.vid.get_frame()
                        except RuntimeError:
                            break

                    display_frame = clean_frame.copy()
                    dealer_zone, (player_zone, split_zones) = self.video_processor.detect_game_zones(
                        clean_frame, min_card_area=1500, split_gap=40
                    )
                    current_game_state = GameState()

                    # 1. Krupier
                    if dealer_zone is not None:
                        r_min, c_min, r_max, c_max = dealer_zone
                        cv2.rectangle(display_frame, (c_min, r_min), (c_max, r_max), (0, 0, 255), 2)

                        crop = self._crop_with_padding(clean_frame, dealer_zone, pad=8)
                        crop[cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 185] = 0
                        crop = cv2.copyMakeBorder(crop, 150, 150, 150, 150, cv2.BORDER_CONSTANT)
                        
                        upright_cards = self.video_processor.extract_upright_cards(crop)
                        
                        cv2.imshow(f'karta krupie' ,crop)
                        dealer_cards = []
                        for idx, card in enumerate(upright_cards):
                            cv2.imshow(f'karta krupier wyprostowan {idx}' ,card)
                            min_error, matched_name, matched_mask = self.video_processor.detect_card_in_frame(card,self.templates,0.3)
                            if matched_mask is not None:
                                dealer_cards.append(matched_name)

                        if dealer_cards:
                            cards = [Card(c) for c in dealer_cards]
                            current_game_state.dealer_hand = cards
                            cards_value = calculate_hand_value(current_game_state.dealer_hand)
                            cv2.putText(display_frame, f'Wartosc kart krupiera: {cards_value}', (c_min, r_max), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0),1)
                            print(dealer_cards)
                    
                    # 2. Gracz
                    if split_zones is not None and player_zone is not None:
                        current_game_state.player_hand = []
                        for i, zone in enumerate(split_zones):
                            if zone is None:
                                continue
                            r_min, c_min, r_max, c_max = zone
                            cv2.rectangle(display_frame, (c_min, r_min), (c_max, r_max), (255, 0, 0), 2)

                            crop = self._crop_with_padding(clean_frame, zone, pad=8)
                            crop[cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 185] = 0
                            crop = cv2.copyMakeBorder(crop, 150, 150, 150, 150, cv2.BORDER_CONSTANT)

                            upright_cards = self.video_processor.extract_upright_cards(crop)

                            cv2.imshow(f'karta gracz {i}', crop)
                            hand_cards = []
                            for idx, card in enumerate(upright_cards):
                                cv2.imshow(f'karta gracz {i} wyprostowana {idx}', card)
                                min_error, matched_name, matched_mask = self.video_processor.detect_card_in_frame(card, self.templates, 0.3)
                                if matched_mask is not None:
                                    hand_cards.append(matched_name)

                            if hand_cards:
                                cards = [Card(c) for c in hand_cards]
                                current_game_state.player_hand.append(cards)
                                cards_value = calculate_hand_value(cards)
                                
                                cv2.putText(display_frame, f'Wartosc kart: {cards_value}', (c_min, r_max), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0),1)
                                
                                print(f'Gracz {i}:', hand_cards)



                    self.game.update(current_game_state)
                    cv2.imshow("main frame", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    self.running = False
                elif key in (ord("p"), ord("P")):
                    self.paused = not self.paused
                    if not self.paused:
                        last_tick = time.time() - frame_interval
        finally:
            cv2.destroyAllWindows()
            self.vid.destroy()


if __name__ == "__main__":
    app = Application("src/bj_vid.webm", 10)
    
    
    app.apply_test_mode("src/karty_po_splicie.jpg")
    
    
    
    app.run()
        
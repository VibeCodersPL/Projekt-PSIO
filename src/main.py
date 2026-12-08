import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing
from time import sleep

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

    def convert_to_binary(self, frame: np.ndarray):
        temp_frame:np.ndarray
        if frame.ndim == 3:
            temp_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            temp_frame = frame
            
        binary = ((temp_frame < threshold_otsu(temp_frame)) * 255).astype(np.uint8)
        closed_binary = closing(binary)
        
        return closed_binary

    def get_regions_from_binary(self, binary_frame: np.ndarray):
        labels = label(binary_frame)
        regions = regionprops(labels)
        return regions

    def detect_card_in_frame(self, region_frame, templates:dict, error_thresh):
        #TODO: = wykrywanie 10
        resized_region_frame = cv2.resize(
            region_frame,
            (50, 75),
            interpolation=cv2.INTER_NEAREST,
        )
        frame_mask = resized_region_frame > 127
        min_error = 1.0
        matched_name = None
        matched_mask = None

        for name, tmpl_mask in templates.items():
            error = np.mean(np.logical_xor(frame_mask, tmpl_mask))
            if error < min_error and error <= error_thresh:
                min_error = error
                matched_name = name
                matched_mask = tmpl_mask
                
        return (min_error, matched_name, matched_mask)
        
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

        return (dealer_zone, (player_zone, split_zones))




if __name__ == "__main__":
    RECORDING_FPS_COUNT = 30 # ilość fps na nagraniu
    wr = window_renderer("player") #renderer obrazu kamery - nagrania, nie zmieni
    stats_rend = window_renderer("stats") #renderer obrazu testowego
    vid = camera_manager('src/bj_vid.webm') # video - obierane nagranie, albo obraz z kamery
    processor = video_processor() # przetwarzarka obrazu
    cards_names = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
    templates = processor.generate_templates(cards_names) #otwarcie plików z src/normalized_cards i umieszczenie ich w tablicy - jako szablony do rozpoznawania kart
    open_pair_windows = set() # zbiór wszystkich nazw okienek - bedzie potrzebny do wykrywania które trzeba zamknąć, bo znikły pary
    running = False
    input_frame = cv2.imread(filename='src/karty_po_splicie.jpg')
    input_frame = cv2.resize(input_frame, (400,600))

    while True:
        if running:
            src_frame = vid.get_frame # jeżeli działa to pobiera klastkle - przyciskiem p można sobie zastopować program
        else:
            src_frame = input_frame.copy()
            
        dealer_zone, (player_zone, split_zones) = processor.detect_game_zones(
            src_frame, min_card_area=1500, split_gap=40
        )

        # podgląd wykrytych stref 
        if dealer_zone is not None:
            r1, c1, r2, c2 = dealer_zone
            cv2.rectangle(src_frame, (c1, r1), (c2, r2), (0, 0, 255), 2)  # czerwony - krupier

        if player_zone is not None:
            r1, c1, r2, c2 = player_zone
            cv2.rectangle(src_frame, (c1, r1), (c2, r2), (0, 255, 0), 2)  # zielony - gracz

        if split_zones is not None:
            for r1, c1, r2, c2 in split_zones:
                cv2.rectangle(src_frame, (c1, r1), (c2, r2), (255, 0, 0), 2)  # niebieski - split
            
        binary_frame = processor.convert_to_binary(src_frame) # przerobienie na obraz binarny - czarno biały
        regions = processor.get_regions_from_binary(binary_frame) #robi regiony z obrazu który mu damy - można cały ekran, można tylko dany fragment - przyjmuje obraz czarno biały
        filtered_regions = [reg for reg in regions if 80 < reg.area < 300] # wybranie tylko regionów które mnie interesowały - znacznikow kart - po powierzchni



        current_pair_windows = set() # zbiór nazw okienek obecnych par
        match_idx = 0
    
    
        for reg in filtered_regions: # dla każdego z filtrowanych regionów
            min_row, min_col, max_row, max_col = reg.bbox
            region_frame = binary_frame[min_row:max_row, min_col:max_col] #wycięcie regionu z obrazka
            error, matched_name, matched_mask = processor.detect_card_in_frame(region_frame,templates, 0.20) #detekcja karty z danego regionu podajemy wycięty region, zbiór szablonów i maksymalny bład jaki może być 0 - obrazy identyczne 1- obrazy całkowicie przeciwne
            #jeżeli znalazł jakąś karte w danym regionie
            if matched_mask is not None:
                pair_window_name, pair_image = processor.generate_matched_pair_window(
                    region_frame, matched_mask, matched_name, error, match_idx
                ) # wygenerowanie pokazującego obszar rzeczywisty i templatke obok siebie - do sprawdzania, czy dopbrze wykrywa
                cv2.imshow(pair_window_name, pair_image) # wyświetlenie okna
                current_pair_windows.add(pair_window_name) # dodanie nazwy okienka do zbioru obecnych nazw okienek nazw okienek
                match_idx += 1



        #niszczenie okienek z parami które już nie istnieją
        for stale_win in open_pair_windows - current_pair_windows:
            cv2.destroyWindow(stale_win)
        open_pair_windows = current_pair_windows #przypisanie wszystkie okienka otwarde <- obecnie otwarte, bo zamknęliśmy stare okienka

        sleep(1 / RECORDING_FPS_COUNT) #delay - ilość klatek na sekunde - tak pi razy oko
        key = wr.render_window(src_frame) # generowanie kolorowego okeinka z całą planszą
        stats_rend.render_window(binary_frame) # generowanie czarno białego okienka - ja sobie dawał tutaj to co akurat testuje, zeby widzieć
        
        
        if key in (ord('p'), ord('P')):
            running = not running # przycisk P stopuje ekran
        
        if key in (ord("q"), ord("Q"), 27):
            break # q zamyka program

    wr.destroy_windows()
    vid.destroy()
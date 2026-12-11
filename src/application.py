from camera_manager import CameraManager
from video_processor import VideoProcessor
from game.game import Game, Card, GameState, calculate_hand_value
import cv2
import numpy as np
import time

class Application:
    def __init__(self, camera_source, recording_fps_count):
        self.RECORDING_FPS_COUNT = recording_fps_count
        self.vid = CameraManager(camera_source)
        self.video_processor = VideoProcessor()
        self.CARD_NAMES = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
        self.active_card_windows = set()
        self.templates = self.video_processor.generate_templates(self.CARD_NAMES)
        self.running = True
        self.paused = False
        self.test_frame = None
        self.test_mode = False
        self.game = Game(stability_frames=8)

    def apply_test_mode(self, test_frame_name: str = "src/videos-photos/karty_po_splicie.jpg"):
        img = cv2.imread(filename=test_frame_name)
        if img is None:
            raise FileNotFoundError(f"Brak pliku: {test_frame_name}")
        h, w = img.shape[:2]
        target_h = 800
        target_w = int(w * (target_h / h))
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

    def _show_card_window(self, window_name: str, image: np.ndarray, current_windows: set[str]):
        cv2.imshow(window_name, image)
        current_windows.add(window_name)

    def _close_stale_windows(self, current_windows: set[str]):
        for window_name in self.active_card_windows - current_windows:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
        self.active_card_windows = current_windows

    @staticmethod
    def _wrap_text(text: str, max_chars: int = 48) -> list[str]:
        words = text.split()
        if not words:
            return [""]
        lines = []
        current = words[0]
        for w in words[1:]:
            if len(current) + 1 + len(w) <= max_chars:
                current += " " + w
            else:
                lines.append(current)
                current = w
        lines.append(current)
        return lines

    def _build_combined_ui(self, left_frame: np.ndarray, game_state: GameState) -> np.ndarray:
        """Łączy po lewej podgląd gry, a po prawej tabelę pobierającą dane bezpośrednio z obecnego stanu."""
        frame_h, _ = left_frame.shape[:2]
        panel_w = 500
        panel = np.full((frame_h, panel_w, 3), (28, 30, 36), dtype=np.uint8)

        state = self.game.current_state

        dealer_hand = game_state.dealer_hand or []
        if dealer_hand:
            d_cards_str = ", ".join(c.numeral for c in dealer_hand)
            d_val = calculate_hand_value(dealer_hand)
            dealer_lines = [f"Karty: [{d_cards_str}]", f"Suma punktow: {d_val} pkt"]
        else:
            dealer_lines = ["Brak wykrytych kart krupiera"]

        player_hands = game_state.player_hand or []
        if player_hands:
            player_lines = []
            for idx, hand in enumerate(player_hands, start=1):
                p_cards_str = ", ".join(c.numeral for c in hand)
                p_val = calculate_hand_value(hand)
                player_lines.append(f"Reka {idx}: [{p_cards_str}] -> {p_val} pkt")
        else:
            player_lines = ["Brak wykrytych kart gracza"]

        action_lines = self._wrap_text(state.transition_message, max_chars=48)
        move_lines = []
        for raw_line in state.get_available_moves(game_state):
            move_lines.extend(self._wrap_text(raw_line, max_chars=48))

        sections = [
            ("1. OBECNY STAN GRY", [state.display_name], (52, 73, 94), (100, 230, 255)),
            ("2. ZMIANA STANU / CO ZROBIC", action_lines, (75, 58, 35), (120, 230, 255)),
            ("3. KARTY KRUPIERA", dealer_lines, (45, 48, 56), (255, 255, 255)),
            ("4. KARTY GRACZA", player_lines, (45, 48, 56), (255, 255, 255)),
            ("5. MOZLIWE RUCHY / STATUS", move_lines, (40, 62, 50), (160, 255, 180)),
        ]

        margin = 12
        y = 12
        table_w = panel_w - 2 * margin
        header_h = 28
        line_h = 22

        cv2.rectangle(panel, (margin, y), (margin + table_w, y + 34), (20, 22, 26), -1)
        cv2.rectangle(panel, (margin, y), (margin + table_w, y + 34), (95, 105, 120), 1)
        cv2.putText(
            panel,
            "BLACKJACK - PANEL STANU GRY",
            (margin + 12, y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 42

        for title, body_lines, hdr_bg, text_color in sections:
            body_h = max(34, len(body_lines) * line_h + 14)
            box_h = header_h + body_h
            if y + box_h > frame_h - 8:
                break

            cv2.rectangle(panel, (margin, y), (margin + table_w, y + header_h), hdr_bg, -1)
            cv2.putText(
                panel,
                title,
                (margin + 10, y + 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )

            cv2.rectangle(
                panel,
                (margin, y + header_h),
                (margin + table_w, y + box_h),
                (35, 38, 45),
                -1,
            )
            cv2.rectangle(panel, (margin, y), (margin + table_w, y + box_h), (95, 105, 120), 1)

            text_y = y + header_h + 21
            for line in body_lines:
                cv2.putText(
                    panel,
                    line,
                    (margin + 12, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.47,
                    text_color,
                    1,
                    cv2.LINE_AA,
                )
                text_y += line_h

            y += box_h + 8

        return np.hstack([left_frame, panel])

    def run(self):
        frame_interval = 1.0 / self.RECORDING_FPS_COUNT
        last_tick = time.time() - frame_interval

        try:
            while self.running:
                now = time.time()

                if not self.paused and (now - last_tick) >= frame_interval:
                    last_tick = now
                    current_windows = set()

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

                        self._show_card_window("karta krupie", crop, current_windows)
                        dealer_cards = []
                        for idx, card in enumerate(upright_cards):
                            min_error, matched_name, matched_mask, detected_glyph = (
                                self.video_processor.detect_card_in_frame(card, self.templates, 0.3)
                            )
                            card_view = self.video_processor.build_card_with_match_view(
                                card, detected_glyph, matched_mask, matched_name, min_error
                            )
                            self._show_card_window(
                                f"karta krupier wyprostowan {idx}", card_view, current_windows
                            )
                            if matched_mask is not None:
                                dealer_cards.append(matched_name)

                        if dealer_cards:
                            cards = [Card(c) for c in dealer_cards]
                            current_game_state.dealer_hand = cards
                            cards_value = calculate_hand_value(current_game_state.dealer_hand)
                            cv2.putText(
                                display_frame,
                                f"Wartosc kart krupiera: {cards_value}",
                                (c_min, r_max),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (255, 0, 0),
                                1,
                            )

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

                            self._show_card_window(f"karta gracz {i}", crop, current_windows)
                            hand_cards = []
                            for idx, card in enumerate(upright_cards):
                                min_error, matched_name, matched_mask, detected_glyph = (
                                    self.video_processor.detect_card_in_frame(card, self.templates, 0.3)
                                )
                                card_view = self.video_processor.build_card_with_match_view(
                                    card, detected_glyph, matched_mask, matched_name, min_error
                                )
                                self._show_card_window(
                                    f"karta gracz {i} wyprostowana {idx}", card_view, current_windows
                                )
                                if matched_mask is not None:
                                    hand_cards.append(matched_name)

                            if hand_cards:
                                cards = [Card(c) for c in hand_cards]
                                current_game_state.player_hand.append(cards)
                                cards_value = calculate_hand_value(cards)
                                cv2.putText(
                                    display_frame,
                                    f"Wartosc kart: {cards_value}",
                                    (c_min, r_max),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45,
                                    (255, 0, 0),
                                    1,
                                )

                    self._close_stale_windows(current_windows)

                    prev_state = self.game.current_state
                    self.game.update(current_game_state)
                    new_state = self.game.current_state

                    if new_state is not prev_state:
                        print(
                            f"[ZMIANA STANU] {type(prev_state).__name__} -> {type(new_state).__name__}: {new_state.transition_message}"
                        )

                    combined_frame = self._build_combined_ui(display_frame, self.game.stable_game_state)
                    cv2.imshow("main frame", combined_frame)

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

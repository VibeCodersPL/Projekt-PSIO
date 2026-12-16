from camera_manager import CameraManager
from video_processor import VideoProcessor
from game.game import Game, Card, GameState, calculate_hand_value
import cv2
import numpy as np
import time


class Application:
    def __init__(self, camera_source, recording_fps_count):
        self.RECORDING_FPS_COUNT = recording_fps_count
        self.DETECTION_INTERVAL = 1.0  # rozpoznawanie kart co 1 sekundę
        self.vid = CameraManager(camera_source)
        self.CARD_NAMES = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
        self.templates = VideoProcessor.generate_templates(self.CARD_NAMES)
        self.DISPLAY_HEIGHT = 800
        self.debug_window_open = False
        self.running = True
        self.paused = False
        self.test_frame = None
        self.test_mode = False
        self.game = Game(stability_frames=2)
        self.current_fps = 0.0
        self.last_det_ms = 0.0
        self._prev_frame_time = None
        self.cached_overlays: list[tuple[tuple[int, int, int, int], str, str | None]] = []

    def apply_test_mode(self, test_frame_name: str = "src/videos-photos/karty_po_splicie.jpg"):
        img = cv2.imread(filename=test_frame_name)
        if img is None:
            raise FileNotFoundError(f"Brak pliku: {test_frame_name}")
        self.test_frame = img
        self.test_mode = True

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
        if not player_hands and not state.allows_board_clear and self.game.last_known_player_hand:
            player_hands = self.game.last_known_player_hand

        if player_hands:
            player_lines = []
            for idx, hand in enumerate(player_hands, start=1):
                p_cards_str = ", ".join(c.numeral for c in hand)
                p_val = calculate_hand_value(hand)
                player_lines.append(f"Reka {idx}: [{p_cards_str}] -> {p_val} pkt")
        else:
            player_lines = ["Brak wykrytych kart gracza"]

        effective_ui_state = GameState()
        effective_ui_state.dealer_hand = dealer_hand
        effective_ui_state.player_hand = player_hands

        action_lines = self._wrap_text(state.transition_message, max_chars=48)
        move_lines = []
        for raw_line in state.get_available_moves(effective_ui_state):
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
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        fps_text = f"FPS: {self.current_fps:.1f} | Det: {self.last_det_ms:.0f}ms"
        fps_color = (
            (120, 255, 140)
            if self.current_fps >= self.RECORDING_FPS_COUNT * 0.8
            else (80, 100, 255)
        )
        (fps_w, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        cv2.putText(
            panel,
            fps_text,
            (margin + table_w - fps_w - 10, y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            fps_color,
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

    def _draw_overlays(self, display_frame: np.ndarray) -> None:
        """Rysuje ostatnio wykryte strefy i wartości kart na bieżącej klatce wideo."""
        scale_ratio = display_frame.shape[0] / self.DISPLAY_HEIGHT
        font_scale = 0.45 * scale_ratio
        font_thickness = max(1, round(scale_ratio))

        for zone, rect_color, label_text in self.cached_overlays:
            VideoProcessor.draw_predefined_rectangle(display_frame, zone, rect_color)
            if label_text:
                _, c_min, r_max, _ = zone
                cv2.putText(
                    display_frame,
                    label_text,
                    (c_min, r_max),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 0, 0),
                    font_thickness,
                )

    def _process_hand_zone(
        self,
        clean_frame: np.ndarray,
        zone: tuple[int, int, int, int] | None,
        rect_color: str,
        label_prefix: str,
    ) -> tuple[list[Card], list[np.ndarray], tuple[tuple[int, int, int, int], str, str | None] | None]:
        """Przetwarza pojedynczą strefę ręki (krupiera lub gracza) i zwraca wykryte karty, podglądy oraz dane ramki."""
        if zone is None:
            return [], [], None

        crop = VideoProcessor.crop_with_bbox(clean_frame, zone)
        upright_cards = VideoProcessor.extract_upright_cards(crop)

        matched_names = []
        zone_views = []
        for card in upright_cards:
            min_error, matched_name, matched_mask, detected_glyph = (
                VideoProcessor.detect_card_in_frame(card, self.templates, 0.3)
            )
            card_view = VideoProcessor.build_card_with_match_view(
                card, detected_glyph, matched_mask, matched_name, min_error
            )
            zone_views.append(card_view)
            if matched_mask is not None:
                matched_names.append(matched_name)

        if not matched_names:
            return [], zone_views, (zone, rect_color, None)

        cards = [Card(c) for c in matched_names]
        cards_value = calculate_hand_value(cards)
        label_text = f"{label_prefix}: {cards_value}"

        return cards, zone_views, (zone, rect_color, label_text)

    def run(self):
        frame_interval = 1.0 / self.RECORDING_FPS_COUNT
        last_tick = time.time() - frame_interval
        last_detection_time = 0.0

        try:
            while self.running:
                now = time.time()

                if not self.paused and (now - last_tick) >= frame_interval:
                    if self._prev_frame_time is not None:
                        dt = now - self._prev_frame_time
                        if dt > 0:
                            instant_fps = 1.0 / dt
                            self.current_fps = (
                                instant_fps
                                if self.current_fps == 0.0
                                else 0.8 * self.current_fps + 0.2 * instant_fps
                            )
                    self._prev_frame_time = now
                    last_tick = now

                    if self.test_mode:
                        clean_frame = self.test_frame.copy()
                    else:
                        try:
                            clean_frame = self.vid.get_frame(desire_heigth=1200)
                        except RuntimeError:
                            break

                    display_frame = clean_frame.copy()

                    # Rozpoznawanie kart tylko raz na sekundę
                    if (now - last_detection_time) >= self.DETECTION_INTERVAL:
                        t_det_start = time.perf_counter()
                        last_detection_time = now
                        debug_views = []
                        new_overlays = []

                        binary_mask = VideoProcessor.convert_to_binary(
                            clean_frame, thresholding=True, max_threshold=170
                        )
                        dealer_zone, player_zone, split_zones = VideoProcessor.detect_game_zones(
                            binary_mask, min_card_area=1500, split_gap=40
                        )
                        current_game_state = GameState()

                        # 1. Krupier
                        dealer_cards, dealer_views, dealer_overlay = self._process_hand_zone(
                            clean_frame, dealer_zone, "B", "Wartosc kart krupiera"
                        )
                        debug_views.extend(dealer_views)
                        if dealer_overlay is not None:
                            new_overlays.append(dealer_overlay)
                        if dealer_cards:
                            current_game_state.dealer_hand = dealer_cards

                        # 2. Gracz
                        if split_zones is not None:
                            current_game_state.player_hand = []
                            for zone in split_zones:
                                hand_cards, hand_views, hand_overlay = self._process_hand_zone(
                                    clean_frame, zone, "G", "Wartosc kart"
                                )
                                debug_views.extend(hand_views)
                                if hand_overlay is not None:
                                    new_overlays.append(hand_overlay)
                                if hand_cards:
                                    current_game_state.player_hand.append(hand_cards)

                        self.cached_overlays = new_overlays

                        if debug_views:
                            cv2.imshow("podglad kart", np.hstack(debug_views))
                            self.debug_window_open = True
                        elif self.debug_window_open:
                            cv2.destroyWindow("podglad kart")
                            self.debug_window_open = False

                        prev_state = self.game.current_state
                        self.game.update(current_game_state)
                        new_state = self.game.current_state

                        if new_state is not prev_state:
                            print(
                                f"[ZMIANA STANU] {type(prev_state).__name__} -> {type(new_state).__name__}: {new_state.transition_message}"
                            )

                        self.last_det_ms = (time.perf_counter() - t_det_start) * 1000.0

                    self._draw_overlays(display_frame)

                    orig_h, orig_w = display_frame.shape[:2]
                    target_w = int(orig_w * (self.DISPLAY_HEIGHT / orig_h))
                    resized_display = cv2.resize(display_frame, (target_w, self.DISPLAY_HEIGHT))

                    combined_frame = self._build_combined_ui(resized_display, self.game.stable_game_state)
                    cv2.imshow("main frame", combined_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    self.running = False
                elif key in (ord("p"), ord("P")):
                    self.paused = not self.paused
                    if not self.paused:
                        last_tick = time.time() - frame_interval
                        self._prev_frame_time = None
        finally:
            cv2.destroyAllWindows()
            self.vid.destroy()
from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque, Counter

CARDS_DICTIONARY = {
    '2': 2,
    '3': 3,
    '4': 4,
    '5': 5,
    '6': 6,
    '7': 7,
    '8': 8,
    '9': 9,
    '10': 10,
    'J': 10,
    'Q': 10,
    'K': 10,
    'A': -1,
}


class Card:
    def __init__(self, numeral: str):
        self.numeral = numeral
        self.value = CARDS_DICTIONARY[numeral]


def calculate_hand_value(hand: list[Card]) -> int:
    """Oblicza sumę punktów na ręce, traktując Asa (-1) jako 11 lub 1."""
    total = sum(card.value for card in hand if card.value != -1)
    aces = sum(1 for card in hand if card.value == -1)

    total += aces * 11
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1

    return total


class State(ABC):
    display_name: str = ""
    transition_message: str = ""
    allows_board_clear: bool = False

    @abstractmethod
    def check_all_conditions(self, current_state: GameState) -> State:
        pass

    @abstractmethod
    def get_available_moves(self, current_state: GameState) -> list[str]:
        pass


class StartState(State):
    display_name = "START (Oczekiwanie na rozdanie)"
    transition_message = "Nowa partia: poloz karty gracza i krupiera na stole."
    allows_board_clear = True

    def check_all_conditions(self, current_state: GameState) -> State:
        if (
            current_state.player_hand
            and current_state.dealer_hand
            and any(len(hand) > 0 for hand in current_state.player_hand)
            and len(current_state.dealer_hand) > 0
        ):
            return InitialHandState()
        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        return [
            "Status: Oczekiwanie na rozpoczecie partii.",
            "Akcja: Rozdaj karty graczowi i krupierowi.",
        ]


class InitialHandState(State):
    display_name = "ROZDANIE POCZATKOWE (Ruch gracza)"
    transition_message = "Karty rozdane! Ruch gracza: wybierz HIT, STAND, DOUBLE lub SPLIT."
    allows_board_clear = False

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return self

        player_hands = current_state.player_hand
        dealer_hand = current_state.dealer_hand

        # 1. Gracz rozdzielił karty na 2 kupki (Split)
        if len(player_hands) > 1:
            return SplitState()

        first_hand = player_hands[0]
        first_hand_value = calculate_hand_value(first_hand)

        # 2. Natural Blackjack (21 punktów z pierwszych 2 kart)
        if len(first_hand) == 2 and first_hand_value == 21:
            return NaturalBlackjackState()

        # 3. Gracz dobrał kolejną kartę (Hit)
        if len(first_hand) > 2:
            return PlayerHitState()

        # 4. Krupier odkrył drugą kartę (gracz wybrał Stand)
        if len(dealer_hand) >= 2:
            return DealerTurnState()

        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        dealer_hand = current_state.dealer_hand or []
        player_hands = current_state.player_hand or []

        lines = [
            "Ruch gracza (wybierz jedna z opcji):",
            " - HIT: dobierz kolejna karte",
            " - STAND: pas (odkryj 2. karte krupiera)",
        ]
        if player_hands and len(player_hands[0]) == 2:
            c1, c2 = player_hands[0][0], player_hands[0][1]
            lines.append(" - DOUBLE DOWN: podwoj stawke + 1 karta")
            if c1.numeral == c2.numeral or c1.value == c2.value:
                lines.append(" - SPLIT: rozdziel pare na 2 rece")
        if len(dealer_hand) == 1 and dealer_hand[0].numeral == "A":
            lines.append(" - INSURANCE: ubezpieczenie (As krupiera)")
        return lines


class NaturalBlackjackState(State):
    display_name = "NATURAL BLACKJACK (21 pkt)"
    transition_message = "Natural Blackjack (21)! Odkryj 2. karte krupiera."
    allows_board_clear = False

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return self

        dealer_hand = current_state.dealer_hand
        # Czekamy, aż krupier odkryje 2. kartę, żeby wykluczyć remis przy jego Blackjacku
        if len(dealer_hand) >= 2:
            if len(dealer_hand) == 2 and calculate_hand_value(dealer_hand) == 21:
                msg = "Remis - oboje maja Natural Blackjack!"
            else:
                msg = "Wygrana gracza - Natural Blackjack!"
            print(msg)
            return EndState(evaluated=True, result_lines=[msg])

        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        return [
            "Masz Natural Blackjack (21 pkt)!",
            "Oczekiwanie na ruch krupiera:",
            " - Odkryj 2. karte krupiera (sprawdzenie remisu).",
        ]


class PlayerHitState(State):
    display_name = "DOBIERANIE KART (Ruch gracza)"
    transition_message = "Dobrano karte! Gracz decyduje: HIT (kolejna) lub STAND (pas)."
    allows_board_clear = False

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return self

        hand_value = calculate_hand_value(current_state.player_hand[0])

        # Fura gracza (> 21) -> natychmiastowy koniec rundy
        if hand_value > 21:
            msg = f"Fura gracza ({hand_value} pkt) - wygrana krupiera!"
            print(msg)
            return EndState(evaluated=True, result_lines=[msg])

        # Krupier odkrył drugą kartę -> gracz zakończył dobieranie
        if len(current_state.dealer_hand) >= 2:
            return DealerTurnState()

        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        player_hands = current_state.player_hand or []
        if player_hands:
            val = calculate_hand_value(player_hands[0])
            if val > 21:
                return [f"FURA GRACZA ({val} pkt) - przegrana."]
            if val == 21:
                return [
                    "Osiagnieto 21 pkt!",
                    " - STAND: zakoncz i odkryj karte krupiera",
                ]
        return [
            "Ruch gracza:",
            " - HIT: dobierz kolejna karte",
            " - STAND: pas (odkryj 2. karte krupiera)",
        ]


class SplitState(State):
    display_name = "SPLIT (Rozgrywanie 2 rak)"
    transition_message = "Wykryto SPLIT! Rozegraj obie rece (HIT / STAND)."
    allows_board_clear = False

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return self

        hand_values = [calculate_hand_value(hand) for hand in current_state.player_hand]

        # Jeśli wszystkie ręce gracza przekroczyły 21 -> koniec bez ruchu krupiera
        if all(val > 21 for val in hand_values):
            msg = "Fura na obu rekach gracza - wygrana krupiera!"
            print(msg)
            return EndState(evaluated=True, result_lines=[msg])

        # Krupier odkrył drugą kartę -> przejście do tury krupiera
        if len(current_state.dealer_hand) >= 2:
            return DealerTurnState()

        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        return [
            "Ruch gracza (tryb SPLIT):",
            " - HIT: dobierz karte do wybranej reki",
            " - STAND: zakoncz i odkryj 2. karte krupiera",
        ]


class DealerTurnState(State):
    display_name = "TURA KRUPIERA (Oczekiwanie)"
    transition_message = "Gracz zakonczyl ruch. Teraz tura krupiera (dobiera do 17 pkt)."
    allows_board_clear = False

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return self

        dealer_value = calculate_hand_value(current_state.dealer_hand)

        # Krupier dobiera poniżej 17; przy >= 17 (lub furze > 21) kończy ruch
        if dealer_value > 21:
            print(f"Fura krupiera ({dealer_value} pkt)!")
            return EndState(evaluated=False)

        if dealer_value >= 17:
            print(f"Krupier zatrzymuje się na {dealer_value} pkt.")
            return EndState(evaluated=False)

        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        dealer_hand = current_state.dealer_hand or []
        dealer_val = calculate_hand_value(dealer_hand) if dealer_hand else 0
        return [
            "OCZEKIWANIE NA RUCH KRUPIERA:",
            f" - Krupier ma obecnie {dealer_val} pkt.",
            " - Krupier musi dobierac karty do min. 17 pkt.",
        ]


class EndState(State):
    display_name = "KONIEC RUNDY (Podsumowanie)"
    transition_message = "Koniec rundy! Sprawdz wynik i zbierz karty ze stolu."
    allows_board_clear = True

    def __init__(self, evaluated: bool = False, result_lines: list[str] | None = None):
        self.evaluated = evaluated
        self.result_lines: list[str] = result_lines or []

    def check_all_conditions(self, current_state: GameState) -> State:
        no_dealer_cards = not current_state.dealer_hand
        no_player_cards = not current_state.player_hand or all(
            len(hand) == 0 for hand in current_state.player_hand
        )

        # Gdy karty znikną ze stołu, wracamy do oczekiwania na nową partię
        if no_dealer_cards and no_player_cards:
            return StartState()

        if not self.evaluated and current_state.player_hand and current_state.dealer_hand:
            self.result_lines = self._evaluate_winner(current_state)
            self.evaluated = True

        return self

    def get_available_moves(self, current_state: GameState) -> list[str]:
        if not self.evaluated and current_state.player_hand and current_state.dealer_hand:
            self.result_lines = self._evaluate_winner(current_state)
            self.evaluated = True

        lines = ["KONIEC RUNDY - WYNIK:"]
        for res in self.result_lines:
            lines.append(f" - {res}")
        lines.append("Co zrobic: Zbierz karty ze stolu (nowa gra).")
        return lines

    @staticmethod
    def _evaluate_winner(current_state: GameState) -> list[str]:
        dealer_value = calculate_hand_value(current_state.dealer_hand)
        results = []

        for idx, hand in enumerate(current_state.player_hand, start=1):
            player_value = calculate_hand_value(hand)
            prefix = f"Reka {idx} ({player_value} vs {dealer_value}):"

            if player_value > 21:
                line = f"{prefix} Wygrana krupiera (fura gracza)"
            elif dealer_value > 21:
                line = f"{prefix} Wygrana gracza (fura krupiera)"
            elif player_value > dealer_value:
                line = f"{prefix} Wygrana gracza"
            elif player_value < dealer_value:
                line = f"{prefix} Wygrana krupiera"
            else:
                line = f"{prefix} Remis"

            print(line)
            results.append(line)

        return results


class GameState:
    def __init__(self):
        self.dealer_hand: list[Card] | None = None
        self.player_hand: list[list[Card]] | None = None


class Game:
    def __init__(self, stability_frames: int = 6):
        self.current_state: State = StartState()
        self.stable_game_state: GameState = GameState()
        self.prev_game_state: GameState = GameState()
        self.last_known_player_hand: list[list[Card]] | None = None
        self.stability_frames: int = stability_frames
        self._history: deque[tuple] = deque(maxlen=stability_frames)
        self._state_by_sig: dict[tuple, GameState] = {}

    @staticmethod
    def _has_player_cards(game_state: GameState) -> bool:
        return bool(
            game_state.player_hand
            and any(len(hand) > 0 for hand in game_state.player_hand)
        )

    @staticmethod
    def _build_signature(game_state: GameState) -> tuple:
        dealer_sig = tuple(sorted(c.numeral for c in (game_state.dealer_hand or [])))
        player_sig = tuple(
            sorted(
                tuple(sorted(c.numeral for c in hand))
                for hand in (game_state.player_hand or [])
            )
        )
        return (dealer_sig, player_sig)

    def update(self, new_game_state: GameState) -> None:
        effective_state = new_game_state

        # Jeśli obecny stan nie przewiduje wyczyszczenia planszy, podtrzymujemy ostatnią znaną rękę gracza
        if (
            not self.current_state.allows_board_clear
            and not self._has_player_cards(new_game_state)
            and self.last_known_player_hand
        ):
            effective_state = GameState()
            effective_state.dealer_hand = new_game_state.dealer_hand
            effective_state.player_hand = [list(hand) for hand in self.last_known_player_hand]

        sig = self._build_signature(effective_state)
        self._history.append(sig)
        self._state_by_sig[sig] = effective_state

        active_sigs = set(self._history)
        for old_sig in list(self._state_by_sig):
            if old_sig not in active_sigs:
                del self._state_by_sig[old_sig]

        most_common_sig, count = Counter(self._history).most_common(1)[0]
        required_votes = max(1, self.stability_frames // 2)

        if count >= required_votes:
            self.prev_game_state = self.stable_game_state
            self.stable_game_state = self._state_by_sig[most_common_sig]
            self.current_state = self.current_state.check_all_conditions(self.stable_game_state)

            if self._has_player_cards(self.stable_game_state):
                self.last_known_player_hand = [
                    list(hand) for hand in self.stable_game_state.player_hand
                ]
            elif self.current_state.allows_board_clear:
                self.last_known_player_hand = None


if __name__ == '__main__':
    player_cards = [[Card('2'), Card('3'), Card('4')], [Card('A'), Card('Q'), Card('J')]]
    dealer_cards = [Card('K'), Card('K'), Card('2')]

    game_state = GameState()
    game_state.dealer_hand = dealer_cards
    game_state.player_hand = player_cards

    game = Game(stability_frames=1)
    for _ in range(5):
        print("Aktualny stan:", type(game.current_state).__name__)
        game.update(game_state)
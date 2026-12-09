from __future__ import annotations
from abc import ABC, abstractmethod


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

    @abstractmethod
    def check_all_conditions(self, current_state: GameState) -> State:
        pass


class StartState(State):

    def check_all_conditions(self, current_state: GameState) -> State:
        if (
            current_state.player_hand
            and current_state.dealer_hand
            and any(len(hand) > 0 for hand in current_state.player_hand)
            and len(current_state.dealer_hand) > 0
        ):
            return InitialHandState()
        return self


class InitialHandState(State):

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return StartState()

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


class NaturalBlackjackState(State):

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return StartState()

        dealer_hand = current_state.dealer_hand
        # Czekamy, aż krupier odkryje 2. kartę, żeby wykluczyć remis przy jego Blackjacku
        if len(dealer_hand) >= 2:
            if len(dealer_hand) == 2 and calculate_hand_value(dealer_hand) == 21:
                print("Remis — oboje mają Natural Blackjack!")
            else:
                print("Wygrana gracza — Natural Blackjack!")
            return EndState(evaluated=True)

        return self


class PlayerHitState(State):

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return StartState()

        hand_value = calculate_hand_value(current_state.player_hand[0])

        # Fura gracza (> 21) -> natychmiastowy koniec rundy
        if hand_value > 21:
            print(f"Fura gracza ({hand_value} pkt) — wygrana krupiera!")
            return EndState(evaluated=True)

        # Krupier odkrył drugą kartę -> gracz zakończył dobieranie
        if len(current_state.dealer_hand) >= 2:
            return DealerTurnState()

        return self


class SplitState(State):

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return StartState()

        hand_values = [calculate_hand_value(hand) for hand in current_state.player_hand]

        # Jeśli wszystkie ręce gracza przekroczyły 21 -> koniec bez ruchu krupiera
        if all(val > 21 for val in hand_values):
            print("Fura na obu rękach gracza — wygrana krupiera!")
            return EndState(evaluated=True)

        # Krupier odkrył drugą kartę -> przejście do tury krupiera
        if len(current_state.dealer_hand) >= 2:
            return DealerTurnState()

        return self


class DealerTurnState(State):

    def check_all_conditions(self, current_state: GameState) -> State:
        if not current_state.player_hand or not current_state.dealer_hand:
            return StartState()

        dealer_value = calculate_hand_value(current_state.dealer_hand)

        # Krupier dobiera poniżej 17; przy >= 17 (lub furze > 21) kończy ruch
        if dealer_value > 21:
            print(f"Fura krupiera ({dealer_value} pkt)!")
            return EndState(evaluated=False)

        if dealer_value >= 17:
            print(f"Krupier zatrzymuje się na {dealer_value} pkt.")
            return EndState(evaluated=False)

        return self


class EndState(State):

    def __init__(self, evaluated: bool = False):
        self.evaluated = evaluated

    def check_all_conditions(self, current_state: GameState) -> State:
        no_dealer_cards = not current_state.dealer_hand
        no_player_cards = not current_state.player_hand or all(
            len(hand) == 0 for hand in current_state.player_hand
        )

        # Gdy karty znikną ze stołu, wracamy do oczekiwania na nową partię
        if no_dealer_cards and no_player_cards:
            return StartState()

        if not self.evaluated and current_state.player_hand and current_state.dealer_hand:
            self._evaluate_winner(current_state)
            self.evaluated = True

        return self

    @staticmethod
    def _evaluate_winner(current_state: GameState) -> None:
        dealer_value = calculate_hand_value(current_state.dealer_hand)

        for idx, hand in enumerate(current_state.player_hand, start=1):
            player_value = calculate_hand_value(hand)
            prefix = f"Ręka {idx} ({player_value} vs {dealer_value}):"

            if player_value > 21:
                print(f"{prefix} Wygrana krupiera (fura gracza)")
            elif dealer_value > 21:
                print(f"{prefix} Wygrana gracza (fura krupiera)")
            elif player_value > dealer_value:
                print(f"{prefix} Wygrana gracza")
            elif player_value < dealer_value:
                print(f"{prefix} Wygrana krupiera")
            else:
                print(f"{prefix} Remis")


class GameState:

    def __init__(self):
        self.dealer_hand: list[Card] | None = None
        self.player_hand: list[list[Card]] | None = None


class Game:

    def __init__(self):
        self.current_state: State = StartState()
        self.prev_game_state: GameState = GameState()

    def update(self, new_game_state: GameState) -> None:
        self.current_state = self.current_state.check_all_conditions(new_game_state)
        self.prev_game_state = new_game_state


if __name__ == '__main__':
    player_cards = [[Card('2'), Card('3'), Card('4')], [Card('A'), Card('Q'), Card('J')]]
    dealer_cards = [Card('K'), Card('K'), Card('2')]

    game_state = GameState()
    game_state.dealer_hand = dealer_cards
    game_state.player_hand = player_cards

    game = Game()
    for _ in range(5):
        print("Aktualny stan:", type(game.current_state).__name__)
        game.update(game_state)
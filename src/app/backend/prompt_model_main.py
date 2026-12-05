import json
import numpy as np
from src.data_and_model.api_call_scripts.get_player_collection import get_card_levels_and_evo_hero as get_collection


# --- Constants --- #
MIN_DECKS_TO_GENERATE = 1
MAX_DECKS_TO_GENERATE = 10
MAX_CARD_ATTEMPTS = MAX_DECKS_TO_GENERATE * 10
MAX_DECK_ATTEMPTS = MAX_DECKS_TO_GENERATE * 10
FORCED_WINCON_INDEX = 3
DECK_SIZE = 8
DUEL_DECKS_TO_GENERATE = 4
TOP_K_SAMPLE_PERCENTAGE_RANGE = [0.2, 1.0]
META_TEMPERATURE_RANGE = [1, 5]


# --- Prompt --- #
num_decks = 5
meta = 100
input_card_names = ["Giant Skeleton", "Evo Lumberjack"]
excluded_card_names = []
for card in input_card_names:
    if card in excluded_card_names:
        raise Exception(f"{card} in input cards and excluded cards.")

player_tag = ""
force_wincon_preset = True

# --- Load data and model --- #
with open("../../../data/processed_data/card_ids.json", encoding="utf-8") as f:
    card_ids  = json.load(f)

cards_to_remove = []
if player_tag:
    player_card_levels, player_evos, player_heroes = get_collection(player_tag)
    for card in card_ids:
        if card[:3] == "Evo":
            if card[4:] not in player_evos:
                cards_to_remove.append(card)
        elif card[:4] == "Hero":
            if card[5:] not in player_heroes:
                cards_to_remove.append(card)

card_names = {}
for card, id in card_ids.items():
    card_names[id] = card

model_weights = np.load("../../../saved_models/main_model_weights.npz")
def forward(x, model_weights):
    x = np.maximum(x @ model_weights["fc1.weight"].T + model_weights["fc1.bias"], 0)
    x = np.maximum(x @ model_weights["fc2.weight"].T + model_weights["fc2.bias"], 0)
    x = np.maximum(x @ model_weights["fc3.weight"].T + model_weights["fc3.bias"], 0)
    x = x @ model_weights["fc4.weight"].T + model_weights["fc4.bias"]

    return x

with open("deck_builder_rules/wincons.json", encoding="utf-8") as f:
    wincons = json.load(f)

wincon_names = set(wincons["All Wincons"])
hard_wincon_names = set(wincons["Hard Wincons"])
for card in cards_to_remove:
    if card in wincon_names:
        wincon_names.remove(card)
    if card in hard_wincon_names:
        hard_wincon_names.remove(card)

wincon_ids = set()
for name in wincon_names:
    wincon_ids.add(card_ids[name])

hard_wincon_ids = set()
for name in hard_wincon_names:
    hard_wincon_ids.add(card_ids[name])

used_wincons_names = {}
for name in hard_wincon_names:
    if name not in cards_to_remove:
        used_wincons_names[card_ids[name]] = False


# --- Misc helper functions --- #
def get_card_type(card):
    if card in ["Archer Queen", "Boss Bandit", "Goblinstein", "Golden Knight",
                "Little Prince", "Mighty Miner", "Monk","Skeleton King"]:
        return "Champion"
    if card[:3] == "Evo":
        return "Evo"
    if card[:4] == "Hero":
        return "Hero"

    return "Base"


def get_base_card(card):
    card_type = get_card_type(card)
    if card_type == "Evo":
        return card.removeprefix("Evo ")
    elif card_type == "Hero":
        return card.removeprefix("Hero ")
    return card


def identical_base_card_check(card1, card2):
    return get_base_card(card1) == get_base_card(card2)


def identical_decks_check(deck_1, deck_2):
    deck_1.sort()
    deck_2.sort()
    if deck_1 == deck_2:
        return True
    else:
        return False


def get_evo_champion_hero_count(deck):
    evo_count = 0
    champion_hero_count = 0

    for card in deck:
        card_type = get_card_type(card)
        if card_type == "Evo":
            evo_count += 1
        elif card_type == "Hero" or card_type == "Champion":
            champion_hero_count += 1

    total_count = evo_count + champion_hero_count

    return evo_count, champion_hero_count, total_count


def is_eligible_card_type(deck, card):
    card_type = get_card_type(card)
    if card_type == "Base":
        return True

    evo_count, champion_hero_count, total_count = get_evo_champion_hero_count(deck)

    if total_count == 3:
        return False
    if card_type == "Evo" and evo_count == 2:
        return False
    if card_type == "Hero" and champion_hero_count == 2:
        return False
    if card_type == "Champion" and champion_hero_count == 2:
        return False

    return True


def meta_percentage_to_range_value(meta_percentage, value_range):
    if meta_percentage < 0:
        meta_percentage = 0
    elif meta_percentage > 100:
        meta_percentage = 100

    flipped_meta = 1 - (meta_percentage / 100)

    return value_range[0] + (value_range[1] - value_range[0]) * flipped_meta


# --- Main helper functions --- #
def generate_next_card(meta_percentage, out_deck, excluded_cards, force_wincon=False): # Predict the next card given an incomplete deck
    visible = np.zeros(len(card_ids), dtype=np.float32)
    for card in out_deck:
        visible[card_ids[card]] = 1.0
    visible = np.expand_dims(visible, 0)

    logits = forward(visible, model_weights)
    logits = np.where(visible.astype(bool), float("-inf"), logits)
    for wincon_id, used in used_wincons_names.items():
        if used:
            logits[0, wincon_id] = float("-inf")
    for card in excluded_cards:
        logits[0, card_ids[card]] = float("-inf")
    for card in cards_to_remove:
        logits[0, card_ids[card]] = float("-inf")
    if force_wincon:
        not_wincon = np.ones(len(card_ids), dtype=bool)
        for index in hard_wincon_ids:
            not_wincon[index] = False
        logits[0, not_wincon] = float("-inf")
        if not np.isfinite(logits).any():
            return None

    temperature = meta_percentage_to_range_value(meta_percentage, META_TEMPERATURE_RANGE)
    logits = logits / temperature

    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probabilities = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)).astype(np.float64)

    top_indices = np.argsort(probabilities, axis=-1)[:, ::-1][:, :int(len(card_ids) * meta_percentage_to_range_value(meta_percentage, TOP_K_SAMPLE_PERCENTAGE_RANGE))]
    top_probabilities = np.take_along_axis(probabilities, top_indices, axis=-1)
    final_probabilities = np.zeros_like(probabilities)
    np.put_along_axis(final_probabilities, top_indices, top_probabilities, axis=1)
    final_probabilities = final_probabilities / final_probabilities.sum()
    prediction = int(np.random.choice(len(card_ids), p=final_probabilities[0]))

    if not is_eligible_card_type(out_deck, card_names[prediction]):
        return None

    return prediction


def generate_deck(meta_percentage, input_cards, excluded_cards, used_wincons, force_wincon=False): # Generate a deck given an incomplete input deck and a list of excluded cards
    out_deck = input_cards.copy()
    picked_wincons = []
    has_wincon = False
    for card in input_cards:
        if card_ids[card] in wincon_ids:
            has_wincon = True
        if card_ids[card] in used_wincons:
            used_wincons[card_ids[card]] = True

    attempts = 0
    while len(out_deck) < DECK_SIZE and attempts < MAX_CARD_ATTEMPTS:
        attempts += 1

        force = force_wincon and not has_wincon and len(out_deck) == FORCED_WINCON_INDEX
        prediction = generate_next_card(meta_percentage, out_deck, excluded_cards, force_wincon=force)
        if prediction is None:
            continue

        is_duplicate = False
        for card in out_deck:
            is_duplicate = identical_base_card_check(card_names[prediction], card)
            if is_duplicate:
                break
        if is_duplicate:
            continue

        if prediction in wincon_ids:
            has_wincon = True
        if prediction in used_wincons:
            picked_wincons.append(prediction)

        out_deck.append(card_names[prediction])

    while len(out_deck) < DECK_SIZE:
        out_deck.append("") # For cases where an incomplete deck was generated (ie max attempts exceeded)

    return out_deck, picked_wincons, has_wincon


# --- Main function --- #
def output(num_decks_to_generate, meta_percentage, input_cards, excluded_cards, used_wincons, force_wincon=False): # Generate a specified amount of decks
    if num_decks_to_generate < MIN_DECKS_TO_GENERATE:
        num_decks_to_generate = MIN_DECKS_TO_GENERATE
    elif num_decks_to_generate > MAX_DECKS_TO_GENERATE:
        num_decks_to_generate = MAX_DECKS_TO_GENERATE

    unique_decks_generated = []
    attempts = 0
    while len(unique_decks_generated) < num_decks_to_generate and attempts < MAX_DECK_ATTEMPTS:
        attempts += 1

        out_deck, picked_wincons, has_wincon = generate_deck(meta_percentage, input_cards, excluded_cards, used_wincons, force_wincon)
        if "" in out_deck:
            continue

        deck_already_generated = False
        for deck in unique_decks_generated:
            if identical_decks_check(deck, out_deck):
                deck_already_generated = True
                break

        #if has_wincon and not deck_already_generated:
        if not deck_already_generated:
            for id in picked_wincons:
                used_wincons_names[id] = True
            sorted_out_deck = out_deck.copy()
            sorted_out_deck.sort()
            for card in sorted_out_deck:
                print(card)
            print()
            unique_decks_generated.append(out_deck)

    print(f"Generated {len(unique_decks_generated)} decks.")


# --- Duel decks function --- #
def duel_output(meta_percentage, excluded_cards, used_wincons, force_wincon=False):
    unavailable_cards = set(excluded_cards + cards_to_remove)
    available_base_cards = set()

    for card in card_ids:
        if card not in unavailable_cards:
            available_base_cards.add(get_base_card(card))
    if len(available_base_cards) < (DECK_SIZE * DUEL_DECKS_TO_GENERATE):
        raise ValueError(f"Player does not have enough cards unlocked or has too many cards excluded.")

    for wincon_id in used_wincons:
        used_wincons[wincon_id] = False

    duel_decks = []
    overall_attempts = 0
    while len(duel_decks) < DUEL_DECKS_TO_GENERATE and overall_attempts < MAX_DECK_ATTEMPTS:
        overall_attempts += 1

        used_cards = excluded_cards.copy()
        duel_decks = []

        individual_attempts = 0
        while len(duel_decks) < DUEL_DECKS_TO_GENERATE and individual_attempts < MAX_DECK_ATTEMPTS:
            individual_attempts += 1

            input_cards = []
            out_deck, picked_wincons, has_wincon = generate_deck(meta_percentage, input_cards, used_cards, used_wincons, force_wincon)
            if "" in out_deck:
                continue

            duel_decks.append(out_deck)
            for card in out_deck:
                for other_card in card_ids:
                    if identical_base_card_check(card, other_card):
                        used_cards.append(other_card)

    if len(duel_decks) < DUEL_DECKS_TO_GENERATE:
        duel_decks = []

    for deck in duel_decks:
        sorted_out_deck = deck.copy()
        sorted_out_deck.sort()
        for card in sorted_out_deck:
            print(card)
        print()


duel_output(meta_percentage=meta, excluded_cards=excluded_card_names, used_wincons=used_wincons_names, force_wincon=force_wincon_preset)
import urllib.request as r
import json
from src.data_and_model.api_call_scripts.modular_functions import get_base_url, load_api_key, save_to_json

BASE = get_base_url()

def fetch_player_collection(key, player_tag):
    endpoint = f"/players/%23{player_tag}"
    request = r.Request(BASE + endpoint, None, {"Authorization": "Bearer %s" % key})
    response = r.urlopen(request).read().decode("utf-8")

    return json.loads(response)


def get_card_levels_and_evo_hero(collection):
    # 1=evo 2=hero 3=both
    card_levels = {}
    card_evos = []
    card_heroes = []

    for card in collection["cards"]:
        level = 16 - card["maxLevel"] + card["level"]
        card_levels[card["name"]] = level

        evo_hero_level = card.get("evolutionLevel", None)
        if evo_hero_level is not None:
            if evo_hero_level == 1:
                card_evos.append(card["name"])
            elif evo_hero_level == 2:
                card_heroes.append(card["name"])
            elif evo_hero_level == 3:
                card_evos.append(card["name"])
                card_heroes.append(card["name"])

    return card_levels, card_evos, card_heroes

player_collection = fetch_player_collection(load_api_key(), "JQYPRRG0")
card_levels, card_evos, card_heroes = get_card_levels_and_evo_hero(player_collection)
for level in card_levels:
    print(f"{level}: {card_levels[level]}")
for evo in card_evos:
    print(f"Evo {evo}")
for hero in card_heroes:
    print(f"Hero {hero}")
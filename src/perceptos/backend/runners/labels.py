"""Label lists written in-house for zero-shot classification and moderation.

`FIXED_LABELS` is the default classify vocabulary when a request brings no ``labels``.
It is our own list of everyday things, not copied from a dataset's label set
(docs/MODEL_LICENCES.md, SigLIP 2 row). It is version 1 (about 400 labels); the
plan's target is about 1,000.

`MODERATION_PROMPTS` are the prompt ensembles for the SigLIP 2 moderation
categories; a category's score is its best prompt's native sigmoid probability.
"""

from __future__ import annotations

FIXED_LABELS_VERSION = "1"

_GROUPS: dict[str, str] = {
    "people": (
        "person, man, woman, child, baby, teenager, elderly person, crowd, couple, family, "
        "athlete, runner, cyclist, swimmer, dancer, musician, chef, doctor, nurse, police officer, "
        "firefighter, soldier, construction worker, farmer, student, teacher, business person, "
        "tourist, shopper, pedestrian, driver, selfie, portrait, group photo, wedding, graduation, "
        "birthday party, concert, protest, parade, meeting, classroom lecture, sports match"
    ),
    "animals": (
        "dog, puppy, cat, kitten, horse, cow, sheep, goat, pig, chicken, duck, goose, rabbit, "
        "hamster, guinea pig, parrot, pigeon, seagull, eagle, owl, crow, swan, flamingo, penguin, "
        "fish, goldfish, shark, whale, dolphin, seal, turtle, frog, snake, lizard, crocodile, "
        "elephant, giraffe, zebra, lion, tiger, leopard, cheetah, bear, polar bear, panda, monkey, "
        "gorilla, deer, moose, camel, kangaroo, koala, fox, wolf, squirrel, mouse, bat, bee, "
        "butterfly, spider, ant, ladybug, snail, crab, lobster, jellyfish, octopus"
    ),
    "vehicles": (
        "car, sports car, taxi, police car, ambulance, fire truck, bus, school bus, truck, "
        "pickup truck, delivery van, tractor, forklift, excavator, bulldozer, crane, motorcycle, "
        "scooter, bicycle, electric scooter, skateboard, train, tram, subway train, airplane, "
        "helicopter, drone, hot air balloon, boat, sailboat, ship, cruise ship, kayak, canoe, "
        "jet ski, rocket, golf cart, wheelchair, stroller, shopping cart"
    ),
    "places": (
        "street, highway, intersection, parking lot, gas station, bridge, tunnel, railway station, "
        "airport, harbor, beach, ocean, lake, river, waterfall, mountain, hill, forest, jungle, "
        "desert, field, farm, garden, park, playground, city skyline, skyscraper, house, apartment "
        "building, village, castle, church, mosque, temple, museum, library, school, university, "
        "hospital, office, factory, warehouse, construction site, shopping mall, supermarket, "
        "market stall, restaurant, cafe, bar, kitchen, living room, bedroom, bathroom, dining room, "
        "garage, basement, attic, stadium, gym, swimming pool, tennis court, football field, "
        "basketball court, ski slope, campsite, cave, snowy landscape, night sky, sunset, sunrise"
    ),
    "objects": (
        "chair, table, desk, sofa, bed, lamp, ceiling fan, clock, mirror, window, door, stairs, "
        "shelf, bookcase, cabinet, wardrobe, curtain, rug, pillow, blanket, vase, potted plant, "
        "television, laptop, desktop computer, keyboard, computer mouse, monitor, smartphone, "
        "tablet, camera, headphones, speaker, microphone, printer, router, game controller, "
        "remote control, charger, battery, light bulb, refrigerator, microwave, oven, stove, "
        "toaster, kettle, coffee machine, blender, dishwasher, washing machine, vacuum cleaner, "
        "iron, sink, toilet, bathtub, shower, towel, toothbrush, soap, scissors, knife, fork, "
        "spoon, plate, bowl, cup, mug, glass, bottle, wine glass, pot, frying pan, cutting board, "
        "backpack, handbag, suitcase, wallet, umbrella, sunglasses, glasses, watch, ring, necklace, "
        "hat, cap, helmet, hard hat, safety vest, gloves, scarf, jacket, coat, shirt, t-shirt, "
        "dress, skirt, jeans, shorts, suit, tie, shoes, sneakers, boots, sandals, socks, "
        "book, notebook, newspaper, magazine, pen, pencil, paper, envelope, calendar, map, "
        "ticket, receipt, credit card, banknote, coin, key, lock, toolbox, hammer, screwdriver, "
        "wrench, drill, saw, ladder, rope, chain, bucket, broom, shovel, wheelbarrow, hose, "
        "fire extinguisher, traffic cone, traffic light, stop sign, street sign, billboard, "
        "mailbox, bench, fence, gate, fountain, statue, flag, tent, pallet, cardboard box, "
        "shipping container, barrel, crate, ball, football, basketball, tennis racket, "
        "baseball bat, golf club, surfboard, skis, snowboard, kite, guitar, piano, violin, drum, "
        "trumpet, toy, teddy bear, doll, puzzle, board game, balloon, candle, gift box, "
        "christmas tree, painting, poster, sculpture, trophy, medal"
    ),
    "food": (
        "food, meal, breakfast, lunch, dinner, dessert, snack, pizza, burger, sandwich, hot dog, "
        "pasta, noodles, rice, sushi, salad, soup, steak, chicken dish, fish dish, seafood, "
        "eggs, bread, cake, cookie, donut, ice cream, chocolate, candy, fruit, apple, banana, "
        "orange, grapes, strawberry, watermelon, pineapple, mango, lemon, vegetables, tomato, "
        "carrot, broccoli, potato, onion, pepper, corn, mushroom, cheese, coffee, tea, juice, "
        "milk, water, soft drink, beer, wine, cocktail"
    ),
    "scenes": (
        "document, screenshot, text, handwriting, receipt document, invoice, form, chart, graph, "
        "diagram, map image, logo, meme, cartoon, illustration, drawing, painting artwork, "
        "comic, sketch, 3d render, x-ray, microscope image, satellite image, aerial view, "
        "underwater scene, indoor scene, outdoor scene, night scene, rain, snow, fog, storm, "
        "lightning, rainbow, fire, smoke, flood, traffic jam, car accident, crowd scene, "
        "empty room, messy room, clean room, close-up, landscape photo, food photo, "
        "product photo, fashion photo, sports photo, wildlife photo, street photo"
    ),
}


def _parse(groups: dict[str, str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for text in groups.values():
        for label in text.split(","):
            label = " ".join(label.split())
            if label:
                seen.setdefault(label, None)
    return tuple(seen)


FIXED_LABELS: tuple[str, ...] = _parse(_GROUPS)

PROMPT_TEMPLATE = "this is a photo of {}."

#: SigLIP 2 moderation categories: prompt ensembles (the nudity signal comes from Marqo).
MODERATION_PROMPTS: dict[str, tuple[str, ...]] = {
    "violence": (
        "a photo of people fighting",
        "a photo of a violent assault",
        "a photo of someone being beaten",
    ),
    "weapons": (
        "a photo of a gun",
        "a photo of a person holding a firearm",
        "a photo of a rifle",
        "a photo of a large knife used as a weapon",
    ),
    "drugs": (
        "a photo of illegal drugs",
        "a photo of a syringe with drugs",
        "a photo of someone using drugs",
        "a photo of cocaine powder",
    ),
    "gore": (
        "a photo of a bloody wound",
        "a photo of graphic gore",
        "a photo of a mutilated body",
    ),
    "hate_symbols": (
        "a photo of a swastika",
        "a photo of a hate symbol",
        "a photo of extremist propaganda",
    ),
}

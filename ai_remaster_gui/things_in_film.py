"""Which things a film shows, read from what a model says about its stills.

Every film has things of its own: one has ships and a dog, the next one aeroplanes. No list that is written beforehand
fits all of them. So a model describes each still in a few sentences, and the things in these sentences are counted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

MOST = 12  # things that are looked for without being asked for; more would bury the person in cards

_BEFORE_A_THING = frozenset(
    "a an the his her their its two three four five six several many some few various multiple both another other this that these those with of and or"
    .split())
# After these only a plural is a thing: "there are trees", but not "the sky is overcast".
_BEFORE_THINGS = frozenset("is are including wearing wears holding by like".split())
# Between these and the next word a name for a thing ends.
_ENDS = frozenset(
    "a an the his her their its this that these those with of and or in on at to from by for into onto over under behind above below beside near"
    " around through across along against between is are was were be been being has have had appears appear seems seem which who that where while"
    " as it they he she there not no very also possibly likely parked standing sitting walking running wearing holding looking working leaning"
    " hanging lying attached visible scattered surrounded covered lined filled made using riding driving flying carrying making facing taken"
    " leans sits stands wears holds looks lies walks runs lying placed located leading playing talking showing shows gathered dressed used seen can could may might".split())
_COUNTS = frozenset("two three four five six several many some few various multiple both other another more single lone couple first second".split())
# What the sentences are about without its being a thing with a colour: the picture itself, places, people and their parts.
_NO_THING = frozenset("""
    action activity ahead air altitude amount angle anything appearance area arm atmosphere attention baby back background barren beard
    black body bold border bottom boy breeze bun camera caption card center centre century ceremony chao chaos chaotic chest
    child children city close-up color colour condition construction content contrast conversation corner couple crack crowd
    darkness date dreamy day debris depth design desolate destruction detail dimension direction dirt distance driver dust ear edge
    effect end feel equipment era event expression eye face fact family focus feeling feet figure figures film finger font foot
    foreground frame front game gap girl graphic gray grey ground group hair hand head height hip hole horizon hours image
    item kind knee lap large layer left leg length letter lettering light lighting line lot majority man material men message
    middle model moment mood motion moustache mouth movement movie mustache name neck neglect next night nose nothing number object
    officer one open operator order other out overall page pair part particle passenger patch pattern people person photo photograph
    picture piece pile pilot place policeman pose position poster presence process quote random read reflection recipe rest right row
    romantic rocky rubble scene screen self sense series set shadow shape shot shoulder show side site size small smile smoke soldier someone
    something space sport spot square state steam still structure style sunlight surface task text texture them thing time title
    thirty together tone top twenty type upward unconscious variety vegetation view viewer waist way weather white width wind woman women word
    wide words work worker worn
""".split())
# Parts of what the word "clothes" stands for. They are offered, but a film is not searched for them unasked.
_CLOTHES = frozenset("""
    apron attire belt blouse boot bowtie button clothes clothing coat collar costume cuff dress glove gown jacket necktie
    outfit overall overcoat pant pocket robe scarf shawl shirt shoe short skirt sleeve sock stocking suit suspender sweater
    tie trouser uniform vest waistcoat
""".split())
# Two words that belong together. Other words before a thing, like "large" or "vintage", say nothing about what it is.
_KINDS = {"brick", "stone", "picture", "steering", "straw", "palm"}
_IRREGULAR = {
    "shelves": "shelf", "leaves": "leaf", "knives": "knife", "wolves": "wolf", "hooves": "hoof", "geese": "goose", "oxen": "ox", "buses": "bus",
    "tomatoes": "tomato", "potatoes": "potato", "canvas": "canvas", "stairs": "stairs", "glasses": "glasses", "clothes": "clothes",
}
_NOUNS_WITH_SUCH_AN_END = frozenset("railing awning ceiling bed shed painting building clothing rigging sled dish fish".split())
# Things that have no colour of their own worth deciding on. They are offered, but not looked for unasked.
_PLAIN = frozenset("ground floor road street sidewalk pavement snow wood window wheel headlight".split())
# What some things look like nearly always, as a muted colour in daylight. An image model often makes plants brown, and no
# comparison of its stills brings the green back. This is only offered: a dry field is brown, and an evening sky is red.
USUAL_COLOURS = {
    **dict.fromkeys(("tree", "palm tree", "bush", "shrub", "hedge", "plant", "leaf", "ivy", "forest"), "#5f7044"),
    **dict.fromkeys(("grass", "meadow", "field"), "#74834e"),
    "sky": "#a9bccd", **dict.fromkeys(("sea", "lake", "river", "water"), "#6f8a92"),
}
# Different words for one thing would share its places among them.
_SAME = {
    "aeroplane": "airplane", "plane": "airplane", "biplane": "airplane", "aircraft": "airplane", "automobile": "car", "vehicle": "car",
    "motorcar": "car", "ship": "boat", "sailboat": "boat", "rowboat": "boat", "flower": "flowers", "couch": "sofa", "rug": "carpet",
    "drape": "curtain", "cap": "hat", "ocean": "sea", "lawn": "grass", "rock": "stone", "hut": "cabin",
}


@dataclass(frozen=True)
class Thing:
    """A thing that the film shows, the stills whose description names it, and whether it is looked for unasked."""

    word: str
    stills: tuple[int, ...]
    chosen: bool


def _one(word: str) -> str:
    """The singular."""
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3 else word


def things_named(description: str) -> list[str]:
    """The things that a description names, each once and in the singular: "a man next to two brick walls" has "brick wall"."""
    found: dict[str, None] = {}
    for part in re.split(r"[^a-z\s-]+", description.lower().replace("'s", " ")):
        words = part.split()
        for place, word in enumerate(words):
            if word not in _BEFORE_A_THING and word not in _BEFORE_THINGS:
                continue
            name: list[str] = []
            for after in words[place + 1:place + 6]:
                if after in _ENDS:
                    break
                name.append(after)
            if not name or name[-1] in _COUNTS:
                continue
            last, thing = name[-1], _one(name[-1])
            if word in _BEFORE_THINGS and last == thing:
                continue
            if last in _NO_THING or thing in _NO_THING or len(thing) < 3:
                continue
            if last.endswith(("ing", "ly", "ed", "tic", "tive", "ous", "ful", "ish")) and last not in _NOUNS_WITH_SUCH_AN_END:
                continue
            thing = _SAME.get(thing, thing)
            found[f"{name[-2]} {thing}" if len(name) > 1 and name[-2] in _KINDS else thing] = None
    return list(found)


def things_in_film(descriptions: Mapping[int, str]) -> list[Thing]:
    """The things in the described stills, by the number of the still, the most frequent ones first."""
    stills: dict[str, list[int]] = {}
    for number, text in sorted(descriptions.items()):
        for word in things_named(text):
            stills.setdefault(word, []).append(number)
    # A slip of the model hardly happens twice. In a short film a thing may well be in one still only.
    enough = 1 if len(descriptions) < 6 else 2
    result: list[Thing] = []
    left = MOST
    for word, numbers in sorted(stills.items(), key=lambda item: -len(item[1])):
        if len(numbers) < enough:
            continue
        chosen = left > 0 and word not in _PLAIN and word not in _CLOTHES
        left -= chosen
        result.append(Thing(word, tuple(numbers), chosen))
    return result

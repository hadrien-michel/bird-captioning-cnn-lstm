"""Attribute fact-check: does the caption say something true about *this* bird? (pure Python)

A small rule-based parser extracts colour -> body-part claims from a tokenized caption:

* attributive form: a run of colour words, then a run of part words
  ("white belly and breast" -> (white, belly), (white, breast));
* copular form: a part word, optionally "that"/"which", then "is"/"are" and colour words
  ("the wings are grey" -> (grey, wing)).

Each claim is checked against CUB's own labels for the image: the claim (c, part) is true if
``has_<group>_color::<c>`` is 1 for one of the attribute groups the part maps to. Two label
references are used: the per-image labels (faithful to the photo, noisy crowd labels) and the
class-level majority labels (for each species, 1 if more than half of its *training* images
have it: clean but species-typical).

Fact precision = true claims / all claims. It is read with three controls:
* claims per caption (a caption that says nothing makes no false claim);
* a shuffled control: the same claims checked against another image's labels. The grounding
  gap = precision(own image) - precision(other image). A caption written without looking at
  the image has a gap of about zero;
* a human ceiling: the same measure on a human caption.

Known limits: colour claims only (not shape, size or pattern); the labels are noisy; colour
names are subjective (brown / buff / rufous). The parser was read by hand on 100 val human
captions: on the 50 not used to write the rules, all 119 extracted claims were correct readings
of the sentence, and about 6 colour statements were missed ("black feathers on its face",
"mainly white coloration", "grey tarsals").
"""
from __future__ import annotations

import random

# Colour words found in captions -> the CUB colour they mean.
COLOUR_WORDS = {
    "blue": "blue", "brown": "brown", "iridescent": "iridescent", "purple": "purple",
    "rufous": "rufous", "grey": "grey", "gray": "grey", "yellow": "yellow", "olive": "olive",
    "green": "green", "pink": "pink", "orange": "orange", "black": "black", "white": "white",
    "red": "red", "buff": "buff",
    # close synonyms, mapped to the nearest of CUB's 15 colour values
    "tan": "buff", "beige": "buff", "cream": "buff", "rust": "rufous", "rusty": "rufous",
    "golden": "yellow", "brownish": "brown", "greyish": "grey", "grayish": "grey",
    "yellowish": "yellow", "reddish": "red", "orangish": "orange", "blueish": "blue",
    "bluish": "blue", "greenish": "green", "blackish": "black", "whitish": "white",
}

# Words allowed inside or right after a colour run without breaking it.
MODIFIERS = {"light", "dark", "bright", "pale", "dull", "deep", "vivid", "mostly", "all",
             "completely", "entirely", "mainly", "primarily", "predominantly",
             "solid", "colored", "coloured", "toned", "spotted", "striped", "speckled",
             "streaked", "mottled"}

# Part word -> CUB colour-attribute groups (the claim is true if any group has the colour).
PART_GROUPS = {
    "wing": ["wing"], "wings": ["wing"], "primaries": ["wing"], "secondaries": ["wing"],
    "coverts": ["wing"],
    "belly": ["belly"], "abdomen": ["belly"], "stomach": ["belly"],
    "breast": ["breast"], "breasts": ["breast"], "chest": ["breast"],
    "throat": ["throat"], "chin": ["throat"],
    "crown": ["crown"], "crest": ["crown"],
    "nape": ["nape"], "neck": ["nape", "throat"],
    "back": ["back"],
    "tail": ["upper_tail", "under_tail"], "rectrices": ["upper_tail", "under_tail"],
    "retrices": ["upper_tail", "under_tail"],
    "bill": ["bill"], "beak": ["bill"], "bills": ["bill"], "beaks": ["bill"],
    "leg": ["leg"], "legs": ["leg"], "feet": ["leg"], "foot": ["leg"], "tarsus": ["leg"],
    "tarsi": ["leg"],
    "eye": ["eye"], "eyes": ["eye"],
    "forehead": ["forehead"],
    "head": ["crown", "forehead", "nape"],
    "underbelly": ["underparts", "belly"], "underside": ["underparts", "belly"],
    "underparts": ["underparts"], "upperparts": ["upperparts"],
    "body": ["primary", "upperparts", "underparts"],
    "bird": ["primary"],
}
# Canonical part name used to report a claim (wings -> wing, beak -> bill, ...)
PART_CANON = {w: ("+".join(g) if len(g) > 1 else g[0]) for w, g in PART_GROUPS.items()}
# A part word followed by one of these names a marking, not the part's colour:
# "black eye ring", "white wing bars", "dark eye stripe".
MARKINGS = {"ring", "rings", "stripe", "stripes", "brow", "brows", "line", "lines", "patch",
            "patches", "bar", "bars", "band", "bands", "spot", "spots"}
JOIN = {"and", "or"}           # words that link two colours or two parts
COPULA = {"is", "are"}         # "the wings ARE grey"
RELATIVE = {"that", "which"}   # "wings THAT are grey"


def extract_claims(tokens: list[str]) -> set[tuple[str, str]]:
    """Set of (colour, part_word) claims found in a tokenized caption."""
    claims = set()
    n = len(tokens)
    i = 0
    # read the caption word by word, looking for "colour ... part" or "part is colour"
    while i < n:
        w = tokens[i]
        if w in COLOUR_WORDS:                                    # attributive form
            colours, j = _colour_run(tokens, i)
            parts, k = _part_run(tokens, j)
            for c in colours:
                for p in parts:
                    claims.add((c, p))
            i = max(k, i + 1) if parts else i + 1
            continue
        if w in PART_GROUPS and not (i + 1 < n and tokens[i + 1] in MARKINGS):   # copular form
            j = i + 1
            if j < n and tokens[j] in RELATIVE:
                j += 1
            if j < n and tokens[j] in COPULA:
                colours, k = _colour_run(tokens, j + 1)
                for c in colours:
                    claims.add((c, w))
                if colours:
                    i = k
                    continue
        i += 1
    return {(c, PART_CANON[p]) for c, p in claims}


def _colour_run(tokens, i):
    """Colours starting at i (modifiers and 'and'/'or' between colours allowed)."""
    colours, n = [], len(tokens)
    while i < n:
        w = tokens[i]
        if w in COLOUR_WORDS:
            colours.append(COLOUR_WORDS[w])
            i += 1
        elif w in MODIFIERS:
            i += 1
        elif w in JOIN and i + 1 < n and (tokens[i + 1] in COLOUR_WORDS or tokens[i + 1] in MODIFIERS):
            i += 1
        else:
            break
    return colours, i


def _part_run(tokens, i):
    """Part words starting at i, joined by 'and'/'or' (a join followed by a colour stops)."""
    parts, n = [], len(tokens)
    while i < n:
        w = tokens[i]
        if w in PART_GROUPS:
            if i + 1 < n and tokens[i + 1] in MARKINGS:
                break
            parts.append(w)
            i += 1
        elif w in JOIN and parts and i + 1 < n and tokens[i + 1] in PART_GROUPS:
            i += 1
        else:
            break
    return parts, i


class FactChecker:
    """Scores claims against per-image or class-level attribute labels."""

    def __init__(self, attribute_names, attributes, species_id, train_indices):
        # (part, colour) -> column of the attribute table, e.g. ("wing", "grey") -> has_wing_color::grey
        self.col = {}
        for k, name in enumerate(attribute_names):
            group, value = name.split("::")
            if group.endswith("_color"):
                self.col[(group[len("has_"):-len("_color")], value)] = k
        self.attributes = attributes
        # class-level majority labels, from training images only
        n_species = max(species_id) + 1
        sums = [[0] * len(attribute_names) for _ in range(n_species)]
        cnt = [0] * n_species
        for i in train_indices:
            s = species_id[i]
            cnt[s] += 1
            row = attributes[i]
            acc = sums[s]
            for k, v in enumerate(row):
                acc[k] += v
        self.class_labels = [[1 if cnt[s] and 2 * v > cnt[s] else 0 for v in sums[s]]
                             for s in range(n_species)]
        self.species_id = species_id

    def is_true(self, claim, labels) -> bool:
        """True if the bird's labels say this part has this colour."""
        colour, part = claim
        for g in part.split("+"):
            k = self.col.get((g, colour))
            if k is not None and labels[k]:
                return True
        return False

    def score(self, captions_tok, image_rows, *, class_level=False, shuffle_seed=None) -> dict:
        """Fact precision of a caption set (captions_tok[k] describes image_rows[k])."""
        rows = list(image_rows)
        if shuffle_seed is not None:
            # control: check each caption against ANOTHER bird's labels
            rows = derangement(rows, shuffle_seed)
        n_claims = n_true = 0
        for toks, r in zip(captions_tok, rows):
            labels = self.class_labels[self.species_id[r]] if class_level else self.attributes[r]
            for claim in extract_claims(toks):
                n_claims += 1
                n_true += self.is_true(claim, labels)
        return {"precision": n_true / n_claims if n_claims else float("nan"),
                "claims": n_claims, "claims_per_caption": n_claims / max(1, len(rows))}

    def report(self, captions_tok, image_rows, seed=0) -> dict:
        """Fact precision on the right bird and on another bird; the difference is the grounding gap."""
        own = self.score(captions_tok, image_rows)
        other = self.score(captions_tok, image_rows, shuffle_seed=seed)
        cls = self.score(captions_tok, image_rows, class_level=True)
        cls_other = self.score(captions_tok, image_rows, class_level=True, shuffle_seed=seed)
        return {"fact_precision": own["precision"], "claims_per_caption": own["claims_per_caption"],
                "fact_precision_shuffled": other["precision"],
                "grounding_gap": own["precision"] - other["precision"],
                "fact_precision_class": cls["precision"],
                "grounding_gap_class": cls["precision"] - cls_other["precision"]}


def derangement(items, seed):
    """A fixed permutation of items with no element left in place (when len > 1)."""
    items = list(items)
    if len(items) < 2:
        return items
    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    # rotate the shuffled order by one: position order[k] receives item order[k+1]
    out = [None] * len(items)
    for k in range(len(order)):
        out[order[k]] = items[order[(k + 1) % len(order)]]
    return out


def self_test() -> None:
    """A few sentences whose claims are known, checked at every start of the program."""
    t = "this bird has a white belly and breast with grey wings and the tail is black".split()
    got = extract_claims(t)
    want = {("white", "belly"), ("white", "breast"), ("grey", "wing"),
            ("black", "upper_tail+under_tail")}
    assert got == want, got
    assert extract_claims("a small yellow and brown bird".split()) == {("yellow", "primary"),
                                                                     ("brown", "primary")}
    assert extract_claims("wings that are dark brown".split()) == {("brown", "wing")}
    assert extract_claims("a white belly and black wings".split()) == {("white", "belly"), ("black", "wing")}
    assert extract_claims("a red crown and black eye ring".split()) == {("red", "crown")}
    d = derangement(list(range(10)), 0)
    assert sorted(d) == list(range(10)) and all(a != b for a, b in zip(d, range(10)))

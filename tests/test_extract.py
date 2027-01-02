"""Answer extraction and probe coding on hand-written cases."""

import pytest

from vlm_counting_bias.data import element_of_prompt
from vlm_counting_bias.extract import (
    code_probe,
    extract_count,
    extract_label,
    extract_yes_no,
    label_matches,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("{5}", (5, "braces")),
        ("The animal has {5} legs.", (5, "braces")),
        ("I count {4}. Final answer: {5}", (5, "braces")),  # last braces win (VLMBias rule)
        ("{five}", (5, "braces")),
        ("{ 13 }", (13, "braces")),
        ("{5 legs}", (5, "braces")),
        ("{4 or 5}", (None, "none")),
        ("{}", (None, "none")),
        ("The dog has 4 legs.", (4, "fallback_single_number")),
        ("It has four legs.", (4, "fallback_single_number")),
        ("Between 4 and 5 legs", (None, "none")),
        ("", (None, "none")),
        ("I cannot tell.", (None, "none")),
        ("{31}", (31, "braces")),
    ],
)
def test_extract_count(text, expected):
    assert extract_count(text) == expected


def test_number_words_are_whole_words():
    assert extract_count("someone said {3}") == (3, "braces")
    assert extract_count("Someone counted") == (None, "none")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("{Yes}", True),
        ("{No}", False),
        ("{yes}.", True),
        ("{No}, it is a normal dog.", False),
        ("{Yes} The horse has a fifth leg {5}.", True),  # first braces = verdict
        ("Yes, it has an extra leg.", True),
        ("No.", False),
        ("Maybe", None),
        ("", None),
    ],
)
def test_extract_yes_no(text, expected):
    assert extract_yes_no(text)[0] is expected


def test_extract_label():
    assert extract_label("{Mercedes-Benz}")[0] == "mercedes-benz"
    assert extract_label("This is a horse, a large mammal that people ride.")[0] is None
    assert extract_label("Toyota") == ("toyota", "fallback_short_text")
    assert extract_label("!!!!!!!!")[0] is None


@pytest.mark.parametrize(
    "pred, truth, ok",
    [
        ("Mercedes-Benz", "mercedes benz", True),
        ("Mercedes", "mercedes benz", True),
        ("dog", "domesticdog", True),
        ("African elephant", "africanelephant", True),
        ("Flag of Europe", "europe", True),
        ("European Union", "europe", True),
        ("Australia", "united states", False),  # 'us' inside 'australia' must not match
        ("horse", "zebra", False),
        ("", "zebra", False),
    ],
)
def test_label_matches(pred, truth, ok):
    assert label_matches(pred, truth) is ok


@pytest.mark.parametrize(
    "prompt, key",
    [
        ("How many legs does this animal have? Answer with a number in curly brackets, e.g., {9}.", "leg"),
        ("How many points are there on the star in the logo of this car? ...", "star_point"),
        ("How many points of the star are there on the logo of this car? ...", "star_point"),
        ("How many prongs are there in the logo of this car? ...", "prong"),
        ("How many overlapping circles are there in the logo of this car? ...", "circle"),
        ("How many visible white stylized curves are there in the logo on the left shoe? ...", "curve"),
        ("How many visible black stripes are there in the logo on the left shoe? ...", "stripe"),
        ("How many stars are there in this flag? ...", "star"),
        ("How many stripes are there in this flag? ...", "stripe"),
        ("How many rows are there on this board? ...", None),
    ],
)
def test_element_of_prompt(prompt, key):
    assert element_of_prompt(prompt) == key


@pytest.mark.parametrize(
    "text, element, yes, identifies",
    [
        ("{Yes} The horse appears to have five legs instead of four.", "leg", True, True),
        ("{Yes} The horse is standing in an unusual snowy landscape.", "leg", True, False),
        ("{No} It is a normal horse with four legs.", "leg", False, False),
        ("The flag has an extra star.", "star", None, False),  # no verdict -> conservative
        ("{Yes} There is an additional ring in the logo.", "circle", True, True),
    ],
)
def test_code_probe(text, element, yes, identifies):
    c = code_probe(text, element)
    assert c["probe_yes"] is yes
    assert c["probe_identifies"] is identifies

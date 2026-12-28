import numpy as np
import torch
from conftest import RED, WHITE, YELLOW, people, person

from soccer_vision.match import _known_numbers, assemble
from soccer_vision.numbers import LOOKS, NumberReader, number_chances, read_numbers
from soccer_vision.teams import sure_number
from soccer_vision.vendor.parseq.model import PARSeq
from soccer_vision.video import open_clip


def written(*texts):
    """What the reader would say of each text when it is quite sure. Letters are None of its first 11 characters."""
    characters = np.zeros((len(texts), 3, 11))
    for i, text in enumerate(texts):
        for k, letter in enumerate(text.ljust(3)):
            if letter != "x":
                characters[i, k, 0 if letter == " " else 1 + int(letter)] = 1
    return characters


def test_only_whole_numbers_from_1_to_99_are_read():
    chance = number_chances(written("7", "10", "99", "0", "07", "123", "x", "1x"))
    assert chance.argmax(1).tolist()[:3] == [7, 10, 99] and chance[:3].max(1).tolist() == [1, 1, 1]
    assert not chance[3:].any()


def test_a_number_needs_looks_that_agree():
    def number(*looks):
        return sure_number(np.array(looks, float).reshape(-1, 2))

    assert number() == 0
    assert number((7, 0.9)) == 0  # a single look is not enough
    assert number((7, 0.9), (7, 0.8), (0, 0)) == 7
    assert number((7, 0.9), (7, 0.8), (9, 0.9)) == 0
    # seen from the side one digit is hidden
    assert number((14, 0.9), (14, 0.8), (4, 0.9)) == 14


def test_one_look_is_enough_for_a_number_the_team_has():
    def number(*looks, known):
        return sure_number(np.array(looks, float).reshape(-1, 2), np.array(known, int))

    assert number((7, 0.9), known=[7, 17]) == 7
    assert number((7, 0.5), known=[7, 17]) == 0
    assert number((7, 0.9), (9, 0.8), known=[7]) == 7  # nobody has a 9
    assert number((7, 0.9), (8, 0.8), known=[7, 8]) == 0
    assert number((9, 0.9), (9, 0.9), (7, 0.9), known=[7]) == 0  # a 9 is not known yet, but seen better
    assert number((7, 0.9), known=[]) == 0


def test_a_long_match_teaches_the_numbers_of_a_team(clip, fits):
    """Ten pieces of the red team surely wear 7. Then one look is enough there, not in the white team."""
    def shirts(sure):
        pieces = [person(t, 6 * t - 30, 20, RED) for t in range(11)] + [person(t, 6 * t - 100, -20, WHITE) for t in range(11, 22)]
        squad = people(*pieces)
        read = np.zeros((len(squad), 2))
        for t in range(22):
            rows = np.flatnonzero(squad.track == t)
            read[rows[: 3 if t < sure else 1 if t in (10, 21) else 0]] = 7, 0.9
        match = assemble(clip, squad, [], {}, fits, [], read=read)
        assert set(match.shirt.tolist()) == {0, 7}
        return [int((match.shirt[match.team == t] == 7).sum()) for t in (0, 1)]

    assert shirts(10) == [11, 0]
    assert shirts(9) == [9, 0]


def test_a_goalkeeper_has_a_number_of_their_team():
    squad = people(*(person(t, 3 * t, 0, YELLOW) for t in range(1, 13)))
    read = np.zeros((len(squad), 2))
    read[squad.track == 12] = 22, 0
    read[np.flatnonzero(squad.track == 12)[0]] = 22, 0.9
    shirt = np.array([0] + [22] * 11 + [0])
    for team, number in (0, 22), (1, 0):
        teams = np.array([-1] + [0] * 11 + [team])
        assert _known_numbers(squad, teams, shirt, read)[12] == number


def test_the_match_knows_the_numbers(clip, fits, squad):
    read = np.zeros((len(squad), 2))
    for track, number in ((2, 23), (20, 31), (30, 5)):
        read[np.flatnonzero(squad.track == track)[::10]] = number, 0.9
    match = assemble(clip, squad, [], {}, fits, [], read=read)
    found = {int(match.shirt[p]): tuple(np.median(match.place[match.people.track == p], axis=0).round()) for p in np.flatnonzero(match.shirt)}
    assert found == {23: (-34, -5), 31: (-50, 0)}  # the number on a referee is none


def test_every_person_is_looked_at_now_and_then(video):
    clip = open_clip(video)
    standing = people(person(0, -55, -28, RED, frames=range(75)), person(1, -50, -28, RED, frames=range(75)))
    standing.box[:] = [20, 40, 60, 140]
    standing.box[standing.track == 1, 3] = 60  # too small to read
    asked = []

    def reader(looks):
        asked.append(looks.shape)
        return np.eye(100)[np.where(np.arange(len(looks)) < 6, 8, 1)] * 0.9

    read = read_numbers(clip, standing, reader)
    # the last two looks say 1, which is not believed
    assert np.flatnonzero(read[:, 1]).tolist() == np.flatnonzero((standing.track == 0) & (standing.frame % 10 == 0))[:6].tolist()
    assert set(read[read[:, 1] > 0, 0]) == {8}
    assert asked == [(8, len(LOOKS), 32, 128, 3)]


def test_only_who_may_have_a_number_is_looked_at_again(monkeypatch):
    monkeypatch.setattr("soccer_vision.numbers.AT_ONCE", 2)
    sizes = []

    class Net:
        def __call__(self, x, length):
            sizes.append(len(x))
            sure = x[:, 0, 0, 0] > 0  # a white picture says 7, a black one nothing
            scores = torch.zeros(len(x), length + 1, 95)
            scores[sure, 0, 8] = scores[sure, 1, 0] = 20
            return scores

    reader = object.__new__(NumberReader)
    reader.device, reader.net = "cpu", Net()
    looks = np.zeros((5, len(LOOKS), 32, 128, 3), np.uint8)
    looks[[1, 3, 4]] = 255
    chance = reader(looks)
    assert chance.argmax(1).tolist() == [0, 7, 0, 7, 7] and chance[1, 7] > 0.99 and not chance[0].any()
    assert sizes == [2, 2, 1] + 3 * [2, 1]


def test_the_network_runs():
    with torch.inference_mode():
        assert PARSeq().eval()(torch.zeros(2, 3, 32, 128), 2).shape == (2, 3, 95)

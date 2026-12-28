import numpy as np
from conftest import RED, people, person

from soccer_vision.match import assemble
from soccer_vision.numbers import LOOKS, number_chances, read_numbers
from soccer_vision.teams import sure_number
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

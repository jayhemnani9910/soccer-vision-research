from types import SimpleNamespace

import numpy as np
import pytest

from soccer_vision.draw import team_colours


@pytest.mark.parametrize(
    "shirts",
    [
        ([60, 130, 108], [135, 126, 100]),  # navy and mid blue
        ([70, 150, 138], [139, 158, 143]),  # maroon and red
        ([98, 168, 157], [210, 124, 128]),  # red and white
    ],
)
def test_the_two_teams_never_look_alike(shirts):
    a, b = (np.array(c, float) for c in team_colours(SimpleNamespace(colours=np.array(shirts, float))))
    assert np.abs(a - b).max() > 60


def test_white_under_warm_lamps_is_white():
    """A cream Leipzig shirt was drawn in the yellow of the referees."""
    white, yellow = team_colours(SimpleNamespace(colours=np.array([[219.0, 131, 143], [210, 125, 190]])))
    assert min(white) > 180
    assert yellow[0] < 100 < yellow[1]

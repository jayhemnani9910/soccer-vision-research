import torch

from soccer_vision.pitch import HEAT_SCALE, _centre


def test_a_peak_between_pixels_is_found_there():
    """A spot centred at (20.4, 14.7), where no pixel is."""
    y, x = torch.meshgrid(torch.arange(30.0), torch.arange(40.0), indexing="ij")
    heat = torch.exp(-((x - 20.4) ** 2 + (y - 14.7) ** 2) / 2)[None, None]
    found = _centre(heat, torch.tensor([[[[20.0 * HEAT_SCALE, 15.0 * HEAT_SCALE, 1.0]]]]))
    assert torch.allclose(found[0, 0, 0] / torch.tensor([HEAT_SCALE, HEAT_SCALE, 1]), torch.tensor([20.4, 14.7, 1.0]), atol=0.03)
    # a peak at the very edge of the picture still works
    assert torch.isfinite(_centre(heat, torch.tensor([[[[0.0, 0.0, 0.0]]]]))).all()

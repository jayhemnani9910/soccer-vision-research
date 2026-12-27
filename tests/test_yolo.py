import numpy as np
import torch

from soccer_vision import yolo


def test_goes_on_when_a_network_cannot_be_compiled(monkeypatch, capsys):
    def no_compiler(net, **options):
        def run(x):
            raise RuntimeError("no C++ compiler")

        return run

    monkeypatch.setattr(torch, "compile", no_compiler)
    net = yolo.compiled(torch.nn.Identity())
    assert net(torch.ones(2)).tolist() == net(torch.ones(2)).tolist() == [1, 1]
    assert capsys.readouterr().out.count("without compiled networks") == 1


def test_boxes_come_back_in_the_pixels_of_the_picture():
    """A picture of an odd shape is resized and padded for the network; its boxes must be moved back."""
    model = yolo.Yolo.__new__(yolo.Yolo)
    model.fast, model.end2end, sizes = False, True, []

    def net(x):
        sizes.append(tuple(x.shape))
        # the white square in the picture, found the way a network would see it
        rows, columns = torch.nonzero(x[0, 0] > 0.9, as_tuple=True)
        return torch.tensor([[[columns.min(), rows.min(), columns.max() + 1, rows.max() + 1, 0.8, 0]]])

    model.net = net
    image = np.zeros((507, 961, 3), np.uint8)
    image[100:200, 300:350] = 255
    (rows,) = model(yolo.upload([image], "cpu"), 0.1)
    assert sizes == [(1, 3, 704, 1280)]
    assert np.abs(rows[0, :4] - [300, 100, 350, 200]).max() < 1

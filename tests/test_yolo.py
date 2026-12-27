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

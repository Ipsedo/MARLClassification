import sys
from pathlib import Path

import pytest
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import move_ablation as ma  # noqa: E402

SIZES = [64, 64]
WINDOW = 12


def episode(rows, cols):
    """One agent, one image: positions over the steps, [Ns + 1, 1, 1, 2]."""
    return th.tensor(list(zip(rows, cols))).view(-1, 1, 1, 2)


def test_static_agent_sees_its_window_only():
    shares, seen = ma.team_coverage(episode([20] * 4, [30] * 4), WINDOW, SIZES)
    assert shares.flatten().tolist() == pytest.approx([144 / 4096] * 4)
    assert seen[0, 20:32, 30:42].all() and seen.sum() == 144


def test_agent_moving_onto_unseen_ground_adds_stride_times_window():
    shares, _ = ma.team_coverage(
        episode([40, 32, 24], [30] * 3), WINDOW, SIZES
    )
    assert (shares.flatten().diff() * 4096).tolist() == pytest.approx([96, 96])


def test_two_agents_on_the_same_window_count_once():
    pos = th.tensor([[20, 30], [20, 30]]).view(1, 2, 1, 2)
    shares, _ = ma.team_coverage(pos, WINDOW, SIZES)
    assert shares.item() == pytest.approx(144 / 4096)


def test_refused_is_a_displacement_asked_and_not_made():
    step_pos = episode([8, 0, 0, 0], [30] * 4)
    moves = th.tensor([[-8, 0], [-8, 0], [0, 0]]).view(3, 1, 1, 2)
    assert ma.refused_moves(step_pos, moves).flatten().tolist() == [
        False,
        True,
        False,
    ]


@pytest.mark.parametrize(
    "pos, name",
    [
        ([20, 30], "interior"),
        ([7, 30], "top"),
        ([8, 30], "interior"),
        ([44, 30], "bottom"),
        ([43, 30], "interior"),
        ([20, 0], "left"),
        ([20, 51], "right"),
        ([0, 0], "top+left"),
    ],
)
def test_zone_is_the_borders_one_stride_away(pos, name):
    code = ma.border_zones(th.tensor(pos), 8, WINDOW, SIZES)
    assert ma.zone_name(int(code)) == name

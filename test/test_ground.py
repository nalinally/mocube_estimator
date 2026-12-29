from mocube_estimator.ground import GroundFrame, stays
import numpy as np
import pytest

EDGE = 0.1131
LYING = {1: (0, 0, 0), 2: (-2, 0, 1), 3: (-2, 0, 0), 4: (-1, 0, 1), 5: (-1, 0, 0)}
ON_ONE = {1: (0, 0, 0), 2: (-1, 0, 0), 3: (1, 0, 0), 4: (2, 0, 0), 5: (0, 0, -1)}


@pytest.mark.parametrize('cells, moving, step, expected', [
    (LYING, {2, 3, 4, 5}, (0, 0, -1), {2, 3, 4, 5}),  # ID1 が上がる
    (LYING, {2}, (0, 0, 1), {1, 3, 4, 5}),
    (LYING, {2, 4}, (1, 0, 0), {1, 3, 5}),            # 上の 2 台が滑る
    (ON_ONE, {5}, (1, 0, 0), {5}),                    # 床の 1 台の上で 4 台が滑る
    (LYING, {2, 3, 4, 5}, (-1, 0, 0), {2, 3, 4, 5}),  # 両方が床なら台数の多い側
])
def test_stays(cells, moving, step, expected):
    assert stays(cells, moving, step) == expected


def run(cells, moving, step, ground=None):
    """手の途中の、床に対する位置 [マス] を返す."""
    ground = ground or GroundFrame(EDGE)
    path = []
    for s in np.linspace(0.0, 1.0, 101):
        places = {i: (np.array(c) + (s * np.array(step) if i in moving else 0.0)) * EDGE
                  for i, c in cells.items()}
        offset = ground.update(places)
        path.append({i: (p + offset) / EDGE for i, p in places.items()})
    return ground, path


def test_origin_module_is_drawn_rising():
    ground, path = run(LYING, {2, 3, 4, 5}, (0, 0, -1))
    for k, places in enumerate(path):
        assert places[1] == pytest.approx((0, 0, k / 100))
        assert places[3] == pytest.approx((-2, 0, 0))
    # 続けて ID1 を下げると、元の位置に戻る
    after = {i: (c if i == 1 else (c[0], c[1], c[2] - 1)) for i, c in LYING.items()}
    _, path = run(after, {2, 3, 4, 5}, (0, 0, 1), ground)
    assert path[-1][1] == pytest.approx((0, 0, 0))


def test_module_on_the_floor_is_drawn_still_under_four():
    ground, path = run(ON_ONE, {5}, (1, 0, 0))
    steps = [np.abs(b[i] - a[i]).max() for a, b in zip(path, path[1:]) for i in a]
    assert max(steps) < 0.04  # 途中で跳ばない
    assert path[-1][5] == pytest.approx((0, 0, 0))
    assert path[-1][1] == pytest.approx((-1, 0, 1))
    after = {**ON_ONE, 5: (1, 0, -1)}
    _, path = run(after, {5}, (1, 0, 0), ground)
    assert path[-1][5] == pytest.approx((0, 0, 0))
    assert path[-1][1] == pytest.approx((-2, 0, 1))

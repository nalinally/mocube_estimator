from mocube_estimator.estimator import Contact, Estimator, parse_grid_positions
import numpy as np
import pytest

L = 0.1


def make_estimator(positions, speed_gain=0.001, origin_id=0):
    """与えた格子座標に置き、全台オンラインにする. ここでのテストは ID0 を固定にして書いている."""
    estimator = Estimator(L, speed_gain, origin_id=origin_id)
    estimator.update_modules((i, True) for i in positions)
    estimator.set_grid_positions(positions, 1.0)
    return estimator


def position(estimator, module_id):
    return estimator.modules[module_id].position


def test_find_contacts_orders_by_axis():
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 0, -1), 3: (2, 2, 0)})
    assert set(estimator.find_contacts()) == {Contact(0, 1, 1), Contact(2, 0, 2)}


def test_find_contacts_needs_face_overlap():
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0)})
    estimator.modules[1].position = np.array([0.95 * L, L, 0.0])
    assert estimator.find_contacts() == []
    estimator.modules[1].position = np.array([0.5 * L, L, 0.0])
    assert estimator.find_contacts() == [Contact(0, 1, 1)]


# 負の側のモジュールの u, r, f のサーボを正回転させると正の側のモジュールが負方向へ、
# 正の側のモジュールの d, l, b のサーボを正回転させると正方向へ動く (実機の向き)
@pytest.mark.parametrize('upper_grid, lower_servo, upper_servo, lower_dir, upper_dir', [
    ((0, 1, 0), 1, 4, (-1, 0, 0), (0, 0, 1)),  # r / l
    ((1, 0, 0), 2, 5, (0, 0, -1), (0, 1, 0)),  # f / b
    ((0, 0, 1), 0, 3, (0, -1, 0), (1, 0, 0)),  # u / d
])
def test_positive_rotation_direction(
        upper_grid, lower_servo, upper_servo, lower_dir, upper_dir):
    for module_id, servo, direction in ((0, lower_servo, lower_dir), (1, upper_servo, upper_dir)):
        estimator = make_estimator({0: (0, 0, 0), 1: upper_grid})
        estimator.set_servo(module_id, servo, 100.0)
        estimator.step(0.1)
        expected = np.array(upper_grid) * L + 0.001 * 100.0 * 0.1 * np.array(direction)
        np.testing.assert_allclose(position(estimator, 0), [0, 0, 0])
        np.testing.assert_allclose(position(estimator, 1), expected)


def test_chain_moves_together():
    # 0 - 1 - 2 と y 方向に並び、0 の r サーボで 1 を +x に動かすと 2 も一緒に動く
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 2, 0)})
    estimator.set_servo(0, 1, -50.0)
    estimator.step(0.2)
    np.testing.assert_allclose(position(estimator, 1), [0.01, L, 0])
    np.testing.assert_allclose(position(estimator, 2), [0.01, 2 * L, 0])


def test_slide_leaves_contact_behind():
    # 2 は 1 の上を +y へ滑り、後ろの 3 から離れる。3 に引きずられない
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 1, 1), 3: (0, 0, 1)})
    estimator.set_servo(1, 0, -100.0)
    estimator.step(0.1)
    # 0.001 * 100 * 0.1 = 0.01 m
    assert position(estimator, 2) == pytest.approx((0.0, L + 0.01, L), abs=1e-6)
    assert position(estimator, 3) == pytest.approx((0.0, 0.0, L), abs=1e-6)


def test_slide_reaches_contact_in_front():
    # 2 は 0 の上を +y へ滑り、前の 3 に近づく。3 に止められない
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 0, 1), 3: (0, 1, 1)})
    estimator.modules[2].position = np.array([0.0, -0.05 * L, L])
    estimator.set_servo(0, 0, -100.0)
    estimator.step(0.01)
    assert position(estimator, 2) == pytest.approx((0.0, -0.05 * L + 0.001, L), abs=1e-6)
    assert position(estimator, 3) == pytest.approx((0.0, L, L), abs=1e-6)


def test_keeps_the_most_normal_contacts():
    # 1 と 2 の間を滑らせる。2 の側は垂直な接触が 1 つ、1 の側は 2 つなので、2 が離れる
    estimator = make_estimator({
        0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 1, 1), 3: (0, 0, 1),
        4: (1, 0, 0), 5: (1, 1, 0)})
    estimator.set_servo(1, 0, -100.0)
    estimator.step(0.1)
    assert position(estimator, 1) == pytest.approx((0.0, L, 0.0), abs=1e-6)
    assert position(estimator, 2) == pytest.approx((0.0, L + 0.01, L), abs=1e-6)


def test_normal_contact_holds_when_nothing_else_decides():
    # 1 は 0 と y 軸の接触だけでつながる。1 の上の 2 を y へ滑らせても、1 は 0 から離れない
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 1, 1)})
    estimator.set_servo(1, 0, -100.0)
    estimator.step(0.1)
    assert position(estimator, 1) == pytest.approx((0.0, L, 0.0), abs=1e-6)
    assert position(estimator, 2) == pytest.approx((0.0, L + 0.01, L), abs=1e-6)


def test_ignores_undeliverable_commands():
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0)})
    estimator.update_modules([(0, False)])
    assert not estimator.set_servo(0, 1, 50.0)   # オフライン
    assert not estimator.set_servo(1, 4, 200.0)  # 範囲外
    assert not estimator.set_servo(1, 6, 50.0)   # サーボ番号外
    assert not estimator.set_servo(9, 0, 50.0)   # 知らないモジュール
    estimator.step(1.0)
    np.testing.assert_allclose(position(estimator, 1), [0, L, 0])


def test_free_and_deadband_stop():
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0)})
    estimator.set_servo(0, 1, -50.0)
    estimator.free_module(0)
    estimator.step(1.0)
    np.testing.assert_allclose(position(estimator, 1), [0, L, 0])

    estimator.deadband = 10.0
    estimator.set_servo(0, 1, -10.0)
    estimator.step(1.0)
    np.testing.assert_allclose(position(estimator, 1), [0, L, 0])


def test_place_anchor_uses_first_online_module():
    estimator = Estimator(L, 0.001, origin_id=1)
    estimator.update_modules([(1, False), (2, False), (3, False)])
    assert estimator.place_anchor(1.0) is None  # まだ誰もオンラインでない

    estimator.update_modules([(1, False), (2, True), (3, False)])
    assert estimator.place_anchor(1.0) == 2
    assert estimator.modules[2].localized
    assert estimator.modules[2].grid == (0, 0, 0)
    assert estimator.fixed_id == 2

    # 2 台目以降は原点に置かず、赤外線で置く
    estimator.update_modules([(1, False), (2, True), (3, True)])
    assert estimator.place_anchor(2.0) is None
    assert estimator.observe(2, 'r', 3, 2.0)
    assert estimator.modules[3].grid == (0, 1, 0)


def test_place_anchor_prefers_id1():
    estimator = Estimator(L, 0.001, origin_id=1)
    estimator.update_modules([(0, True), (1, True), (2, True)])
    assert estimator.place_anchor(1.0) == 1


def test_origin_moves_to_id1_when_it_is_placed():
    estimator = Estimator(L, 0.001, origin_id=1)
    estimator.update_modules([(2, True), (3, True)])
    estimator.place_anchor(1.0)
    estimator.observe(2, 'r', 3, 1.0)

    # 2 の r 面を回すと、固定の 2 ではなく 3 が動く
    estimator.set_servo(2, 1, -10.0)
    estimator.step(1.0)
    np.testing.assert_allclose(position(estimator, 2), [0, 0, 0])
    np.testing.assert_allclose(position(estimator, 3), [0.01, L, 0])
    estimator.set_servo(2, 1, None)

    # ID1 が 2 の l 面側につながったら、ID1 が原点に来るよう全員を平行移動し、固定も ID1 にする
    estimator.update_modules([(1, True)])
    assert estimator.observe(2, 'l', 1, 2.0)
    assert estimator.fixed_id == 1
    assert estimator.modules[1].grid == (0, 0, 0)
    assert estimator.modules[2].grid == (0, 1, 0)
    assert estimator.modules[3].grid == (0, 2, 0)
    np.testing.assert_allclose(position(estimator, 1), [0, 0, 0])
    np.testing.assert_allclose(position(estimator, 2), [0, L, 0])
    np.testing.assert_allclose(position(estimator, 3), [0.01, 2 * L, 0])

    estimator.set_servo(1, 1, -10.0)
    estimator.step(1.0)
    np.testing.assert_allclose(position(estimator, 1), [0, 0, 0])
    np.testing.assert_allclose(position(estimator, 2), [0.01, L, 0])


def test_default_origin_is_id3():
    estimator = Estimator(L, 0.001)
    estimator.update_modules([(1, True), (2, True), (3, True)])
    assert estimator.place_anchor(1.0) == 3


def test_initial_positions_keep_their_origin():
    # 初期配置で置いた座標は動かさない。固定は ID1
    estimator = make_estimator({1: (2, 0, 0), 2: (3, 0, 0)}, origin_id=1)
    assert estimator.fixed_id == 1
    np.testing.assert_allclose(position(estimator, 1), [2 * L, 0, 0])


def test_observe_places_unlocalized_modules():
    estimator = make_estimator({0: (0, 0, 0)})
    estimator.update_modules([(1, True), (2, True)])

    # 1 と 2 はどちらも置かれていないので、まだ反映できない
    assert not estimator.observe(1, 'u', 2, 5.0)
    assert estimator.observe(0, 'r', 1, 5.0)
    assert estimator.observe(1, 'u', 2, 6.0)

    assert estimator.modules[1].grid == (0, 1, 0)
    assert estimator.modules[2].grid == (0, 1, 1)
    assert estimator.modules[2].grid_t == 6.0
    np.testing.assert_allclose(position(estimator, 2), [0, L, L])


def test_observe_places_observer_from_sender():
    estimator = make_estimator({0: (0, 0, 0)})
    estimator.update_modules([(1, True)])
    assert estimator.observe(1, 'f', 0, 5.0)  # 1 の f 面の先に 0 がいる
    assert estimator.modules[1].grid == (-1, 0, 0)


def test_observe_resets_drifted_group():
    # 0 の r 側に 1、その u 側に 2。1 と 2 は推定がずれている
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (0, 1, 1)})
    drift = np.array([0.3 * L, 0.0, 0.0])
    for module_id in (1, 2):
        estimator.modules[module_id].position = estimator.modules[module_id].position + drift
    estimator.modules[1].grid = (5, 1, 0)

    assert estimator.observe(0, 'r', 1, 7.0)
    np.testing.assert_allclose(position(estimator, 1), [0, L, 0])
    np.testing.assert_allclose(position(estimator, 2), [0, L, L])
    assert estimator.modules[1].grid == (0, 1, 0)
    assert estimator.modules[2].grid == (0, 1, 1)
    assert estimator.modules[2].grid_t == 7.0
    np.testing.assert_allclose(position(estimator, 0), [0, 0, 0])


def test_observe_moves_side_without_fixed_module():
    # 1 の r 側に 0 がいるのを 1 が見た。動かすのは ID0 を含まない 1 の側
    estimator = make_estimator({0: (0, 0, 0), 1: (0, -1, 0)})
    estimator.modules[1].position = np.array([0.2 * L, -L, 0.0])

    assert estimator.observe(1, 'r', 0, 3.0)
    np.testing.assert_allclose(position(estimator, 0), [0, 0, 0])
    np.testing.assert_allclose(position(estimator, 1), [0, -L, 0])
    assert estimator.modules[1].grid == (0, -1, 0)


def test_observe_in_loop_moves_sender_only():
    # 2x2 の正方形 (z = 0): 0 (0,0), 1 (0,1), 2 (1,0), 3 (1,1)
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0), 2: (1, 0, 0), 3: (1, 1, 0)})
    estimator.modules[3].position = estimator.modules[3].position + [0.05 * L, 0, 0]

    assert estimator.observe(2, 'r', 3, 4.0)
    np.testing.assert_allclose(position(estimator, 3), [L, L, 0])
    np.testing.assert_allclose(position(estimator, 1), [0, L, 0])


def test_observe_keeps_the_gap_along_the_normal():
    # 0 の r 側の 1 が、面に沿って x に、面に垂直に y にずれている。揃えるのは x だけ
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 1, 0)})
    estimator.modules[1].position = np.array([0.2 * L, 1.05 * L, 0.0])

    assert estimator.observe(0, 'r', 1, 3.0)
    np.testing.assert_allclose(position(estimator, 1), [0, 1.05 * L, 0])
    assert estimator.modules[1].grid == (0, 1, 0)


def test_observe_from_a_cell_away_keeps_the_gap():
    # 1 マス空けて向かい合っているのに受かった。位置も格子座標も 2 マス先のまま
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 2, 0)})
    estimator.modules[1].position = np.array([0.1 * L, 2 * L, 0.0])

    assert estimator.observe(0, 'r', 1, 3.0)
    np.testing.assert_allclose(position(estimator, 1), [0, 2 * L, 0])
    assert estimator.modules[1].grid == (0, 2, 0)


def test_observe_on_two_axes_aligns_both():
    # 床に 3 (-1,0,0) と 0 (0,0,0)、その上に 2 (-1,0,1) と 1 (0,0,1)。1 の推定が 3 方向にずれている
    # 下からの受信で 1 の x と y、横からの受信で y と z が揃う
    estimator = make_estimator({0: (0, 0, 0), 1: (0, 0, 1), 2: (-1, 0, 1), 3: (-1, 0, 0)})
    estimator.modules[1].position = np.array([0.1 * L, 0.05 * L, 1.05 * L])

    assert estimator.observe(0, 'u', 1, 3.0)
    np.testing.assert_allclose(position(estimator, 1), [0, 0, 1.05 * L], atol=1e-12)
    assert estimator.observe(2, 'f', 1, 4.0)
    np.testing.assert_allclose(position(estimator, 1), [0, 0, L], atol=1e-12)


def sliding_estimator():
    """ID1 が ID0 の +x 側から、ID2 の +x 側へ +y に滑っている."""
    estimator = make_estimator({0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0)})
    estimator.set_servo(1, 5, 100.0)  # b 面のサーボの正回転が ID1 を +y へ送る
    return estimator


def test_observe_ignores_contact_being_left_behind():
    estimator = sliding_estimator()
    estimator.modules[1].position = np.array([L, 0.3 * L, 0.0])
    assert estimator.observe(0, 'f', 1, 2.0)
    np.testing.assert_allclose(position(estimator, 1), [L, 0.3 * L, 0.0])


def test_observe_snaps_forward_to_contact_being_approached():
    estimator = sliding_estimator()
    estimator.modules[1].position = np.array([L, 0.95 * L, 0.0])
    assert estimator.observe(2, 'f', 1, 2.0)
    np.testing.assert_allclose(position(estimator, 1), [L, L, 0.0])


def test_observe_while_stopped_snaps_even_past_the_contact():
    estimator = sliding_estimator()
    estimator.modules[1].position = np.array([L, 1.2 * L, 0.0])
    estimator.set_servo(1, 5, 0.0)
    assert estimator.observe(2, 'f', 1, 2.0)
    np.testing.assert_allclose(position(estimator, 1), [L, L, 0.0])


def test_observe_in_loop_moves_the_sliding_module():
    # ID1 は ID0 と ID2 の両方に接しているのでループになる。受信側でも動く方を直す
    estimator = make_estimator({0: (0, 0, 0), 1: (-1, 0, 0), 2: (0, 1, 0)})
    estimator.set_servo(0, 5, -100.0)
    estimator.set_servo(2, 5, -100.0)
    estimator.modules[1].position = np.array([-L, 0.85 * L, 0.0])
    assert estimator.observe(1, 'f', 2, 2.0)
    np.testing.assert_allclose(position(estimator, 1), [-L, L, 0.0])
    np.testing.assert_allclose(position(estimator, 2), [0.0, L, 0.0])


def test_parse_grid_positions():
    assert parse_grid_positions({0: [0, 0, 0], '3': [-2, 1, 0]}) == {
        0: (0, 0, 0), 3: (-2, 1, 0)}
    with pytest.raises(ValueError):
        parse_grid_positions({0: [0, 0]})
    with pytest.raises(ValueError):
        parse_grid_positions({0: [0, 0.5, 0]})
    with pytest.raises(ValueError):
        parse_grid_positions({'a': [0, 0, 0]})
    with pytest.raises(ValueError):
        parse_grid_positions([[0, 0, 0]])


@pytest.mark.parametrize('angle, moved', [(-10.0, 8.0), (10.0, -10.0)])
def test_up_speed_ratio_slows_only_upward_motion(angle, moved):
    estimator = make_estimator({0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 0, -1)})
    estimator.up_speed_ratio = 0.8
    estimator.set_servo(0, 2, angle)  # f 面: 正回転で隣が下がる
    estimator.step(1.0)
    assert position(estimator, 1)[2] == pytest.approx(moved * 0.001)


def test_up_speed_ratio_slows_the_fixed_module_when_it_is_the_one_rising():
    # 床に 2 台。隣の座標が下がるのは、固定の ID0 が上がるということ。下り切っても遅いまま
    estimator = make_estimator({0: (0, 0, 0), 1: (1, 0, 0)})
    estimator.up_speed_ratio = 0.8
    estimator.set_servo(0, 2, 10.0)
    for k in range(1, 6):
        estimator.step(1.0)
        assert position(estimator, 1)[2] == pytest.approx(-0.008 * k)


def drive_up(estimator, measure, true_ratio=0.7, delay=5):
    """ID1 を指令 10 mm/s 相当で 4 秒持ち上げ、本当は true_ratio 倍でしか上がらない様子を画像で知らせる."""
    estimator.set_servo(0, 2, -10.0)
    for i in range(1, 201):
        estimator.step(0.02, i * 0.02)
        if measure and i > delay:
            t = (i - delay) * 0.02
            estimator.observe_vision(t, measure(0.01 * true_ratio * t))
    return position(estimator, 1)[2]


def test_vision_corrects_position_and_speed_even_if_it_arrives_late():
    # 画像の原点はどこでもよく、奥行き (y) は測れない
    def measure(height):
        return {0: (5.0, np.nan, 7.0), 1: (5.0 + L, np.nan, 7.0 + height)}
    grid = {0: (0, 0, 0), 1: (1, 0, 0)}
    assert drive_up(make_estimator(grid), None) == pytest.approx(0.04)
    estimator = make_estimator(grid)
    assert drive_up(estimator, measure) == pytest.approx(0.028, abs=0.0005)
    (track,) = estimator.tracks.values()
    assert track.scale == pytest.approx(0.7, abs=0.03)
    np.testing.assert_allclose(position(estimator, 1)[:2], [L, 0.0])


def test_vision_is_ignored_without_the_fixed_module_or_when_far_off():
    grid = {0: (0, 0, 0), 1: (1, 0, 0)}
    assert drive_up(make_estimator(grid), lambda h: {1: (L, 0.0, h)}) == pytest.approx(0.04)
    far = drive_up(make_estimator(grid), lambda h: {0: (0, 0, 0), 1: (L, 0.0, h + L)})
    assert far == pytest.approx(0.04)


def test_vision_does_not_move_a_module_that_is_not_driven():
    estimator = make_estimator({0: (0, 0, 0), 1: (1, 0, 0)})
    estimator.step(0.02, 0.02)
    assert estimator.observe_vision(0.02, {0: (0, 0, 0), 1: (L, 0, 0.3 * L)}) == 0
    np.testing.assert_allclose(position(estimator, 1), [L, 0, 0])


def run_lift(estimator, seconds, t, height, measured=None, latency=0.1):
    """本当の高さ height(t) を latency 遅れで見せながら進め、終わりの時刻を返す."""
    for _ in range(round(seconds / 0.02)):
        t += 0.02
        estimator.step(0.02, t)
        stamp = t - latency
        estimator.observe_vision(stamp, {0: (0, np.nan, 0), 1: (L, np.nan, height(stamp))})
    return t


def lifted(height):
    """ID1 を ID0 の横で 2 秒上げている途中の推定を返す."""
    estimator = make_estimator({0: (0, 0, 0), 1: (1, 0, 0)})
    estimator.set_servo(0, 2, -20.0)  # 指令どおりなら 0.02 m/s
    return estimator, run_lift(estimator, 2.0, 0.0, height)


def test_ir_does_not_snap_an_axis_confirmed_by_vision():
    estimator, _ = lifted(lambda t: 0.01 * max(t, 0))
    before = position(estimator, 1)
    assert estimator.is_measured(1, 2) and not estimator.is_measured(1, 1)
    estimator.modules[1].position = before + [0, 0.002, 0]
    estimator.free_module(0)
    assert estimator.observe(0, 'f', 1, 2.0)
    np.testing.assert_allclose(position(estimator, 1), before)  # y だけ揃え、高さはそのまま


def test_ir_snaps_again_when_vision_is_lost():
    estimator, t = lifted(lambda t: 0.01 * max(t, 0))
    estimator.free_module(0)
    estimator.step(0.02, t + 1.5)
    assert not estimator.is_measured(1, 2)
    estimator.observe(0, 'f', 1, t + 1.5)
    np.testing.assert_allclose(position(estimator, 1), [L, 0, 0], atol=1e-12)


def test_small_measured_gap_is_touching_only_if_it_was_there_at_rest():
    # ID1 と ID2 の間に、測定の誤差で 2 mm のすき間が見えている。ID0 の上を ID1 が +x へ押していく
    grid = {0: (0, 0, 0), 1: (0, 0, 1), 2: (1, 0, 1)}
    for at_rest in (True, False):
        estimator = make_estimator(grid)
        estimator.modules[2].position = np.array([L + 0.002, 0, L])
        if at_rest:
            estimator.step(0.02, 1.0)
            estimator.observe_vision(1.0, {i: m.position for i, m in estimator.modules.items()})
            estimator.step(0.02, 1.02)
        contact = next(c for c in estimator.find_contacts() if (c.lower, c.upper) == (1, 2))
        assert estimator._apart(contact) == (not at_rest)


def test_vision_keeps_correcting_after_the_servo_stops():
    # 指令が止まってからも 0.15 秒、惰性で進む
    def height(t):
        return 0.02 * min(max(t, 0.0), 2.15)
    estimator, t = lifted(height)
    estimator.set_servo(0, 2, 0.0)
    run_lift(estimator, 1.0, t, height)
    assert position(estimator, 1)[2] == pytest.approx(0.043, abs=0.0005)

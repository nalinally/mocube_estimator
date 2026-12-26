import math

from mocube_estimator.imu import (
    CalibrationError, GRAVITY, load_calibrations, ModuleImu, save_calibrations, to_matrix)
import numpy as np
import pytest


def rot(axis, deg):
    """軸 axis まわりに deg 度の回転行列."""
    axis = np.array(axis, float) / np.linalg.norm(axis)
    half = math.radians(deg) / 2
    return to_matrix([*(axis * math.sin(half)), math.cos(half)])


# IMU の軸 -> モジュールの軸 の本当の回転。わざと大きく傾け、横倒しや裏返しも試す
MOUNTS = [np.eye(3), rot([1, 2, 3], 25), rot([0, 1, 0], 90),
          rot([1, 0, 0], 178) @ rot([0, 0, 1], 130)]
BIAS = np.array([0.02, -0.01, 0.03])


class Bench:
    """本当の取り付けと姿勢から IMU の値を作って ModuleImu に入れる."""

    def __init__(self, mount, imu=None):
        self.mount, self.imu, self.t = mount, imu or ModuleImu(), 100.0

    def feed(self, attitude, seconds=2.5, gyro=(0.0, 0.0, 0.0)):
        for _ in range(int(seconds / 0.05)):
            self.t += 0.05
            accel = self.mount.T @ attitude.T @ np.array([0, 0, GRAVITY])
            self.imu.update(self.t, accel, self.mount.T @ np.array(gyro, float) + BIAS)


def tilt_error(imu, attitude):
    """推定と本当の姿勢で、鉛直上向きの見え方の差 [deg]."""
    up = to_matrix(imu.orientation()).T[:, 2]
    return math.degrees(math.acos(np.clip(up @ attitude.T[:, 2], -1, 1)))


@pytest.mark.parametrize('mount', MOUNTS)
def test_level_then_front_down_recovers_the_mounting(mount):
    bench = Bench(mount)
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    bench.feed(rot([0, 1, 0], 30))  # +x (f 面) が下がる
    bench.imu.calibrate_front_down()
    assert np.allclose(bench.imu.calibration.rotation, mount, atol=1e-6)
    assert np.allclose(bench.imu.calibration.gyro_bias, BIAS)
    for attitude in (rot([1, 0, 0], 20), rot([0, 1, 0], -15), rot([1, 1, 0], 40)):
        bench.feed(attitude, 5.0)
        assert tilt_error(bench.imu, attitude) < 0.1


@pytest.mark.parametrize('mount', MOUNTS)
def test_back_down_gives_the_same_result(mount):
    bench = Bench(mount)
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    bench.feed(rot([0, 1, 0], -30))  # -x (b 面) が下がる
    bench.imu.calibrate_back_down()
    assert np.allclose(bench.imu.calibration.rotation, mount, atol=1e-6)


@pytest.mark.parametrize('mount', MOUNTS)
@pytest.mark.parametrize('degrees', [30, 90, 95])
def test_left_down_gives_the_same_result(mount, degrees):
    bench = Bench(mount)
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    bench.feed(rot([1, 0, 0], degrees))  # -y (l 面) が下がる。90 度なら真下
    bench.imu.calibrate_left_down()
    assert np.allclose(bench.imu.calibration.rotation, mount, atol=1e-6)


@pytest.mark.parametrize('mount', MOUNTS)
def test_level_again_keeps_the_front_direction(mount):
    bench = Bench(rot([0, 1, 0], 3) @ mount)
    bench.imu.calibration = Bench(mount).imu.calibration
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    bench.feed(rot([0, 1, 0], 30))
    bench.imu.calibrate_front_down()
    # 取り付けが 3 度ずれたあと、LEVEL だけをやり直す
    moved = Bench(rot([1, 0, 0], 3) @ bench.mount, bench.imu)
    moved.t = bench.t
    moved.feed(np.eye(3))
    moved.imu.calibrate_level()
    assert np.allclose(moved.imu.calibration.rotation, moved.mount, atol=1e-6)


def test_gyro_tracks_a_turn_before_the_accelerometer_settles():
    bench = Bench(np.eye(3))
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    bench.feed(np.eye(3), 0.5)
    for k in range(1, 21):  # x 軸まわりに 60 deg/s で 60 度
        bench.feed(rot([1, 0, 0], 3 * k), 0.05, (math.radians(60), 0, 0))
    assert tilt_error(bench.imu, rot([1, 0, 0], 60)) < 1.0


def test_calibration_rejects_motion_missing_data_and_wrong_order():
    imu = ModuleImu()
    with pytest.raises(CalibrationError, match='足りません'):
        imu.calibrate_level()
    bench = Bench(np.eye(3))
    bench.feed(np.eye(3))
    with pytest.raises(CalibrationError, match='LEVEL'):
        bench.imu.calibrate_front_down()
    bench.imu.calibrate_level()
    with pytest.raises(CalibrationError, match='10〜100'):
        bench.imu.calibrate_front_down()
    bench.feed(rot([1, 0, 0], 20), 1.0)  # 窓の途中で姿勢が変わった
    with pytest.raises(CalibrationError, match='動いています'):
        bench.imu.calibrate_level()


def test_clock_jump_restarts_from_the_accelerometer():
    bench = Bench(np.eye(3))
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    bench.feed(np.eye(3), 1.0)
    bench.t -= 9 * 3600
    bench.feed(rot([1, 0, 0], 30), 0.1)
    assert tilt_error(bench.imu, rot([1, 0, 0], 30)) < 0.1


def test_save_and_load(tmp_path):
    path = str(tmp_path / 'config' / 'imu.json')
    assert load_calibrations(path) == {}
    bench = Bench(MOUNTS[1])
    bench.feed(np.eye(3))
    bench.imu.calibrate_level()
    save_calibrations(path, {'AA': bench.imu.calibration})
    loaded = load_calibrations(path)['AA']
    assert np.allclose(loaded.rotation, bench.imu.calibration.rotation, atol=1e-5)
    assert np.allclose(loaded.gyro_bias, BIAS, atol=1e-5)

"""
IMU の取り付けの傾きの補正と、傾きの推定. ROS に依存しないので単体テストできる.

IMU は基板ごと傾いて付いているので、IMU の軸とモジュールの軸 (f = +x, r = +y, u = +z) は合わない。
その間の回転 (Calibration.rotation) を次の 2 段で決める。
  1. calibrate_level: 水平に置いたとき、重力の反対向きがモジュールの +z になるようにする
  2. calibrate_front_down: 1 だけでは鉛直まわりの向き (IMU のどちらが f 面か) が決まらない。
     f 面が下がるように傾けたときに、傾く向きが合うようにする (calibrate_back_down は b 面、
     calibrate_left_down は l 面を下げて同じことをする)
1 をやり直しても、2 で決めた向きは残る (前の結果に小さな傾きの直しを足すだけなので)。

傾きは、角速度の積算を、ゆっくり加速度 (重力) に寄せて求める。鉛直まわりの向きは加速度では分からないので扱わない。
"""

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path

import numpy as np

GRAVITY = 9.80665
CALIBRATION_WINDOW = 2.0  # 初期化に使う直前の長さ [s]
MIN_SAMPLES = 20
MAX_ACCEL_STD = 0.2       # 静止とみなす加速度のばらつき [m/s^2]
MAX_GYRO_STD = math.radians(1.0)
MAX_GYRO_BIAS = math.radians(10.0)   # これより大きければ、回っている途中とみなす
MIN_FRONT_TILT = math.radians(10.0)
MAX_FRONT_TILT = math.radians(100.0)  # 面を真下にして置く (90 度) のも、取り付けの傾きの分も含めて許す
TIME_CONSTANT = 0.5       # 加速度に寄せる時定数 [s]
MAX_DT = 0.5              # これより間があいたら (時計が戻っても)、加速度から始めなおす
ACCEL_GATE = 0.15 * GRAVITY  # 大きさが重力とこれ以上違う加速度は、動いている途中なので使わない

UP = np.array([0.0, 0.0, 1.0])
FALLBACK_FILE = '~/.ros/mocube/imu_calibration.json'


class CalibrationError(ValueError):
    """初期化の条件を満たさない (動いている、値が足りないなど)."""


@dataclass
class Calibration:
    rotation: np.ndarray                    # IMU の軸 -> モジュールの軸 (3x3)
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))  # IMU の軸 [rad/s]


def _unit(vector):
    return vector / np.linalg.norm(vector)


def quaternion_to_up(up):
    """単位ベクトル up を +z に向ける最小の回転を四元数 (x, y, z, w) で返す."""
    w = 1.0 + up[2]
    if w < 1e-9:  # 真下向き。どの水平軸まわりでもよいので x 軸まわりに 180 度
        return np.array([1.0, 0.0, 0.0, 0.0])
    return _unit(np.array([up[1], -up[0], 0.0, w]))


def to_matrix(quaternion):
    x, y, z, w = quaternion
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class ModuleImu:
    """1 モジュールの IMU."""

    def __init__(self, calibration=None):
        self.calibration = calibration
        self.accel = np.zeros(3)  # モジュールの軸 [m/s^2] (校正済みのとき)
        self.gyro = np.zeros(3)   # モジュールの軸 [rad/s]
        self._up = None           # モジュールの軸で見た鉛直上向き
        self._samples = deque()   # (時刻, 加速度, 角速度)。IMU の軸のまま

    def update(self, t, accel, gyro):
        """IMU の軸のままの値を 1 つ入れる. t は秒."""
        accel, gyro = np.asarray(accel, float), np.asarray(gyro, float)
        dt = t - self._samples[-1][0] if self._samples else None
        if dt is not None and not 0.0 <= dt <= MAX_DT:
            self._samples.clear()
            self._up = None
        self._samples.append((t, accel, gyro))
        while t - self._samples[0][0] > CALIBRATION_WINDOW:
            self._samples.popleft()
        if self.calibration is None:
            return

        rotation = self.calibration.rotation
        self.accel = rotation @ accel
        self.gyro = rotation @ (gyro - self.calibration.gyro_bias)
        norm = np.linalg.norm(self.accel)
        if self._up is None:
            if norm > 0.0:
                self._up = self.accel / norm
            return
        self._up = _unit(self._up - np.cross(self.gyro, self._up) * dt)
        if abs(norm - GRAVITY) < ACCEL_GATE:
            gain = dt / (TIME_CONSTANT + dt)
            self._up = _unit((1.0 - gain) * self._up + gain * self.accel / norm)

    def orientation(self):
        """ワールドから見たモジュールの傾きの四元数 (x, y, z, w). 鉛直まわりの回転は含まない."""
        return quaternion_to_up(UP if self._up is None else self._up)

    def calibrate_level(self):
        """今の置き方を水平とする. 結果の説明を返す."""
        accel, gyro = self._still_mean()
        previous = np.eye(3) if self.calibration is None else self.calibration.rotation
        up = _unit(previous @ accel)
        self._set_calibration(Calibration(to_matrix(quaternion_to_up(up)) @ previous, gyro))
        angle = math.degrees(math.acos(np.clip(up[2], -1.0, 1.0)))
        return f'水平にしました (直した傾き {angle:.1f} 度)'

    def calibrate_front_down(self):
        """今の傾きを「f 面 (+x) が下がった傾き」とする. 結果の説明を返す."""
        return self._calibrate_down('f', math.pi)

    def calibrate_back_down(self):
        """今の傾きを「b 面 (-x) が下がった傾き」とする. 結果の説明を返す."""
        return self._calibrate_down('b', 0.0)

    def calibrate_left_down(self):
        """今の傾きを「l 面 (-y) が下がった傾き」とする. 結果の説明を返す."""
        return self._calibrate_down('l', math.pi / 2)

    def _calibrate_down(self, face, up_direction):
        """
        今の傾きを face 面が下がった傾きとして、鉛直まわりの向きを決める.

        up_direction は、そのとき鉛直上向きが寄る向き (モジュールの x-y 面で +x から測った角度)。
        f 面が下がると -x 側 (π)、b 面が下がると +x 側 (0)、l 面が下がると +y 側 (π/2) に寄る。
        """
        if self.calibration is None:
            raise CalibrationError('先に水平に置いて LEVEL を実行してください')
        accel, _ = self._still_mean()
        up = _unit(self.calibration.rotation @ accel)
        tilt = math.acos(np.clip(up[2], -1.0, 1.0))
        if not MIN_FRONT_TILT <= tilt <= MAX_FRONT_TILT:
            raise CalibrationError(
                f'傾きが {math.degrees(tilt):.1f} 度です。{face} 面が下がる向きに 10〜100 度傾けてください')
        yaw = up_direction - math.atan2(up[1], up[0])
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self._set_calibration(
            Calibration(turn @ self.calibration.rotation, self.calibration.gyro_bias))
        degrees = (math.degrees(yaw) + 180.0) % 360.0 - 180.0
        return f'f 面の向きを決めました (鉛直まわりに {degrees:.0f} 度直した)'

    def _set_calibration(self, calibration):
        self.calibration = calibration
        self._up = None  # 次の値から新しい軸で始めなおす

    def _still_mean(self):
        """直前の CALIBRATION_WINDOW 秒の平均 (加速度, 角速度). 静止していなければ CalibrationError."""
        samples = self._samples
        if len(samples) < MIN_SAMPLES or \
                samples[-1][0] - samples[0][0] < 0.8 * CALIBRATION_WINDOW:
            raise CalibrationError(f'値が足りません。置いて {CALIBRATION_WINDOW:g} 秒以上待ってください')
        accel = np.array([s[1] for s in samples])
        gyro = np.array([s[2] for s in samples])
        mean_accel, mean_gyro = accel.mean(axis=0), gyro.mean(axis=0)
        if accel.std(axis=0).max() > MAX_ACCEL_STD or gyro.std(axis=0).max() > MAX_GYRO_STD \
                or np.linalg.norm(mean_gyro) > MAX_GYRO_BIAS:
            raise CalibrationError('動いています。静止させてからやり直してください')
        if abs(np.linalg.norm(mean_accel) - GRAVITY) > ACCEL_GATE:
            raise CalibrationError(
                f'加速度の大きさが重力と違います ({np.linalg.norm(mean_accel):.2f} m/s^2)')
        return mean_accel, mean_gyro


# ------------------------------------------------------------
# 保存
# ------------------------------------------------------------

def workspace_calibration_file(package_prefix):
    """WS の config/imu_calibration.json のパス. WS の外なら FALLBACK_FILE (台帳の探し方と同じ)."""
    for install in (Path(package_prefix).parent, Path(package_prefix)):
        if install.name == 'install' and (install.parent / 'src').is_dir():
            return str(install.parent / 'config' / 'imu_calibration.json')
    return os.path.expanduser(FALLBACK_FILE)


def load_calibrations(path):
    """{MAC: Calibration} を読む. ファイルが無ければ空."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return {mac: Calibration(np.array(entry['rotation'], float),
                             np.array(entry['gyro_bias'], float))
            for mac, entry in data.items()}


def save_calibrations(path, calibrations):
    """{MAC: Calibration} を書く."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {mac: {'rotation': np.round(c.rotation, 6).tolist(),
                  'gyro_bias': np.round(c.gyro_bias, 6).tolist()}
            for mac, c in sorted(calibrations.items())}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
        f.write('\n')

"""
state_estimator ノード.

/modules の赤外線の受信状態と /servo_commands の回転指令から各モジュールの位置を推定し、
/module_states と TF (world_frame -> <frame_prefix><id>) に流す。推定の中身は estimator.py。

位置の手動設定:
  - 起動時: パラメータ initial_positions_file の YAML ({id: [x, y, z]} の格子座標)
  - 実行中: サービス set_grid_positions
どちらも無ければ、最初にオンラインになったモジュール (同時なら origin_id、いなければ ID の小さいもの)
を原点に置いて固定とみなし、あとは赤外線で見えた順に置いていく。
IMU: /mocube_<id>/imu/data_raw (IMU の軸のまま) を取り付けの傾きで直し、姿勢を足して
/mocube_<id>/imu/data に流す。TF の回転にも入れる (傾きだけ。鉛直まわりの向きは分からないので 0)。
取り付けの傾きは、水平に置いてサービス calibrate_imu を呼んで決める (中身は imu.py)。
まだ決めていないモジュールと、IMU が途絶えたモジュールの TF の回転は 0 のまま。

origin_id (パラメータ、既定は 3) があとから赤外線でつながったら、原点と固定を origin_id に移す (全員を平行移動する)。
"""

from functools import partial
import os
import time

from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import TransformStamped
from mocube_estimator.estimator import DEFAULT_ORIGIN_ID, Estimator, parse_grid_positions
from mocube_estimator.imu import (
    CalibrationError, load_calibrations, ModuleImu, save_calibrations, workspace_calibration_file)
from mocube_estimator.steady import to_steady
from mocube_msgs.msg import (
    MeasuredAxes,
    MeasuredStates,
    Modules,
    ModuleState,
    ModuleStates,
    ServoCommand,
    ServoCommands,
    VisionPositions,
)
from mocube_msgs.srv import CalibrateImu, SetGridPositions
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster
import yaml

# IrReceiver.address のうち、隣のモジュールの ID ではないもの
NO_RECEPTION = -1
UNKNOWN_SENDER = 255

# IMU がこの秒数届かなければ、TF の回転を 0 に戻す
IMU_TIMEOUT = 1.0


def load_grid_file(path):
    """格子座標の YAML ファイルを {id: (x, y, z)} として読む."""
    with open(path, encoding='utf-8') as f:
        return parse_grid_positions(yaml.safe_load(f) or {})


def to_module_states_msg(modules, stamp):
    """推定状態 (ModuleEstimate) の一覧を ModuleStates メッセージにする."""
    msg = ModuleStates()
    msg.t = stamp
    for module in sorted(modules, key=lambda m: m.id):
        state = ModuleState()
        state.id = int(module.id)
        state.localized = module.localized
        state.position.x, state.position.y, state.position.z = (
            float(v) for v in module.position)
        state.grid_x, state.grid_y, state.grid_z = module.grid
        state.grid_t = float(module.grid_t)
        msg.modules.append(state)
    return msg


def to_imu_msg(imu, header, frame_id):
    """校正済みの ModuleImu の最新の値を、モジュールの軸の Imu メッセージにする."""
    msg = Imu()
    msg.header.stamp = header.stamp
    msg.header.frame_id = frame_id
    (msg.orientation.x, msg.orientation.y,
     msg.orientation.z, msg.orientation.w) = (float(v) for v in imu.orientation())
    # 鉛直まわりは測れないので、分散を大きく (π^2) しておく
    msg.orientation_covariance[0] = msg.orientation_covariance[4] = 1e-3
    msg.orientation_covariance[8] = 9.87
    (msg.linear_acceleration.x, msg.linear_acceleration.y,
     msg.linear_acceleration.z) = (float(v) for v in imu.accel)
    (msg.angular_velocity.x, msg.angular_velocity.y,
     msg.angular_velocity.z) = (float(v) for v in imu.gyro)
    return msg


class StateEstimator(Node):

    def __init__(self):
        super().__init__('state_estimator')

        edge_length_mm = self.declare_parameter('edge_length_mm', 113.1).value
        # 回転指令 1 deg あたりの相対移動速度 [mm/s]。未測定の仮の値
        speed_gain_mm = self.declare_parameter('speed_gain_mm', 2.5705).value
        # 上向きに動くときの、本当の速さ / 指令どおりの速さ。move_server と揃える
        up_speed_ratio = self.declare_parameter('up_speed_ratio', 0.855).value
        deadband = self.declare_parameter('deadband_deg', 0.0).value
        contact_tolerance = self.declare_parameter('contact_tolerance', 0.1).value
        update_period = self.declare_parameter('update_period', 0.02).value
        initial_positions_file = self.declare_parameter('initial_positions_file', '').value
        # 原点に置いて固定するモジュールの ID
        origin_id = self.declare_parameter('origin_id', DEFAULT_ORIGIN_ID).value
        self._world_frame = self.declare_parameter('world_frame', 'world').value
        self._frame_prefix = self.declare_parameter('frame_prefix', 'mocube_').value

        # rosbag の再生 (use_sim_time) では /clock の時刻で動く。一時停止や倍速でも推定が変わらない
        self._simulated = self.get_parameter('use_sim_time').value

        self._estimator = Estimator(
            edge_length_mm / 1000.0, speed_gain_mm / 1000.0, deadband, contact_tolerance,
            origin_id=origin_id, up_speed_ratio=up_speed_ratio)
        self.get_logger().info(f'Origin module: ID {origin_id}')

        if initial_positions_file:
            path = os.path.abspath(os.path.expanduser(initial_positions_file))
            positions = load_grid_file(path)
            self.get_logger().info(f'Loaded {len(positions)} positions from {path}')
            self._estimator.set_grid_positions(positions, self._now())

        # IMU の取り付けの傾き。空なら WS の config/imu_calibration.json
        self._calibration_file = os.path.abspath(os.path.expanduser(
            self.declare_parameter('imu_calibration_file', '').value
            or workspace_calibration_file(get_package_prefix('mocube_estimator'))))
        self._calibrations = load_calibrations(self._calibration_file)  # MAC -> Calibration
        self.get_logger().info(
            f'Loaded {len(self._calibrations)} IMU calibrations from {self._calibration_file}')
        self._macs = {}              # ID -> MAC
        self._imus = {}              # ID -> ModuleImu
        self._imu_received = {}      # ID -> 最後に IMU を受けた時刻 (monotonic)
        self._imu_subscriptions = {}
        self._imu_publishers = {}

        # (id, 面) -> 反映済みの受信時刻。これより新しい受信だけを反映する
        self._processed = {}

        self._modules_subscription = self.create_subscription(
            Modules, 'modules', self._on_modules, 10)
        self._servo_subscription = self.create_subscription(
            ServoCommands, 'servo_commands', self._on_servo_commands, 10)
        # カメラの画像で測った位置 (mocube_vision)。来なければ、指令と赤外線だけで推定する
        self._vision_subscription = self.create_subscription(
            VisionPositions, 'vision/positions', self._on_vision, 10)
        self._service = self.create_service(
            SetGridPositions, 'set_grid_positions', self._on_set_grid_positions)
        self._calibrate_service = self.create_service(
            CalibrateImu, 'calibrate_imu', self._on_calibrate_imu)
        self._publisher = self.create_publisher(ModuleStates, 'module_states', 10)
        self._measured_publisher = self.create_publisher(MeasuredStates, 'vision/used', 10)
        self._tf_broadcaster = TransformBroadcaster(self)

        self._last_step = None if self._simulated else self._elapsed()
        self._timer = self.create_timer(update_period, self._on_timer)

    def _now(self):
        """UNIX 時刻 [s]. 再生では /clock の時刻."""
        return self.get_clock().now().nanoseconds * 1e-9 if self._simulated else time.time()

    def _elapsed(self):
        """経過時間を測るための時刻 [s]. 再生では /clock の時刻."""
        return self._now() if self._simulated else time.monotonic()

    # ------------------------------------------------------------
    # subscription / service
    # ------------------------------------------------------------

    def _on_modules(self, msg):
        for module in msg.modules:
            self._macs[module.id] = module.mac
            if module.id not in self._imu_subscriptions:
                self._imu_subscriptions[module.id] = self.create_subscription(
                    Imu, f'mocube_{module.id}/imu/data_raw', partial(self._on_imu, module.id), 10)
                self._imu_publishers[module.id] = self.create_publisher(
                    Imu, f'mocube_{module.id}/imu/data', 10)
        self._estimator.update_modules((m.id, m.online) for m in msg.modules)
        anchor_id = self._estimator.place_anchor(self._now())
        if anchor_id is not None:
            self.get_logger().info(f'Placed ID {anchor_id} at the origin (first online module)')
        for module in msg.modules:
            for receiver in module.receivers:
                if receiver.address in (NO_RECEPTION, UNKNOWN_SENDER):
                    continue
                key = (module.id, receiver.face)
                # 時計が後ろに飛ぶことがあるので、新しいかどうかは値が変わったかで見る
                if receiver.t == self._processed.get(key):
                    continue
                # どちらもまだ置かれていなければ反映できないので、次の /modules で再試行する
                if self._estimator.observe(
                        module.id, receiver.face, receiver.address, receiver.t):
                    self._processed[key] = receiver.t

    def _on_imu(self, module_id, msg):
        imu = self._imus.get(module_id)
        if imu is None:
            imu = ModuleImu(self._calibrations.get(self._macs[module_id]))
            self._imus[module_id] = imu
            if imu.calibration is None:
                self.get_logger().warning(
                    f'ID{module_id}: IMU is not calibrated. Place it level and call calibrate_imu')
        accel, gyro = msg.linear_acceleration, msg.angular_velocity
        imu.update(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                   (accel.x, accel.y, accel.z), (gyro.x, gyro.y, gyro.z))
        self._imu_received[module_id] = self._elapsed()
        if imu.calibration is not None:
            self._imu_publishers[module_id].publish(
                to_imu_msg(imu, msg.header, f'{self._frame_prefix}{module_id}'))

    def _imu_alive(self, module_id):
        received = self._imu_received.get(module_id)
        return received is not None and self._elapsed() - received < IMU_TIMEOUT

    def _on_calibrate_imu(self, request, response):
        ids = list(request.ids) or sorted(i for i in self._imus if self._imu_alive(i))
        results = []
        succeeded = 0
        for module_id in ids:
            try:
                if not self._imu_alive(module_id):
                    raise CalibrationError('IMU の値が届いていません')
                imu = self._imus[module_id]
                if request.mode == CalibrateImu.Request.LEVEL:
                    text = imu.calibrate_level()
                elif request.mode == CalibrateImu.Request.FRONT_DOWN:
                    text = imu.calibrate_front_down()
                elif request.mode == CalibrateImu.Request.BACK_DOWN:
                    text = imu.calibrate_back_down()
                elif request.mode == CalibrateImu.Request.LEFT_DOWN:
                    text = imu.calibrate_left_down()
                else:
                    raise CalibrationError(f'知らない mode です: {request.mode}')
            except CalibrationError as e:
                results.append(f'ID{module_id}: 失敗 ({e})')
                continue
            self._calibrations[self._macs[module_id]] = imu.calibration
            succeeded += 1
            results.append(f'ID{module_id}: {text}')
        if succeeded:
            save_calibrations(self._calibration_file, self._calibrations)
        response.success = bool(ids) and succeeded == len(ids)
        response.message = ' / '.join(results) or 'IMU の値が届いているモジュールがありません'
        self.get_logger().info(f'Calibrate IMU: {response.message}')
        return response

    def _on_servo_commands(self, msg):
        # mocube_bridge と同じ解釈。届かない指令は Estimator が無視する
        for command in msg.commands:
            if command.mode == ServoCommand.POSITION:
                self._estimator.set_servo(command.module_id, command.servo, command.angle)
            elif command.mode == ServoCommand.FREE:
                if command.servo == ServoCommand.ALL_SERVOS:
                    self._estimator.free_module(command.module_id)
                else:
                    self._estimator.set_servo(command.module_id, command.servo, None)

    def _on_vision(self, msg):
        # 推定は飛ばない時計で進める。時計が飛んだ瞬間のコマは、いつの画像か分からないので使わない
        stamp = msg.t if self._simulated else to_steady(msg.t, self._now(), self._elapsed())
        if stamp is None:
            return
        self._estimator.observe_vision(stamp, {
            p.id: (p.position.x, p.position.y, p.position.z) for p in msg.positions})

    def _on_set_grid_positions(self, request, response):
        positions = {p.id: (p.x, p.y, p.z) for p in request.positions}
        self._estimator.set_grid_positions(positions, self._now())
        response.success = True
        response.message = f'set {len(positions)} positions'
        self.get_logger().info(f'Set grid positions: {positions}')
        return response

    # ------------------------------------------------------------
    # timer
    # ------------------------------------------------------------

    def _on_timer(self):
        now = self._elapsed()
        if self._last_step is None:
            if now == 0.0:
                return  # /clock がまだ来ていない
            self._last_step = now
        # 再生を前に戻したときは時間が逆に進むので、積算しない
        self._estimator.step(max(now - self._last_step, 0.0), now)
        self._last_step = now

        modules = list(self._estimator.modules.values())
        self._publisher.publish(to_module_states_msg(modules, self._now()))
        unix = self._now()
        self._measured_publisher.publish(MeasuredStates(t=unix, modules=[
            MeasuredAxes(id=i, t=[unix - (now - s) if s > 0.0 else 0.0 for s in stamps])
            for i, stamps in sorted(self._estimator.measured.items())]))
        self._broadcast_tf(modules)

    def _broadcast_tf(self, modules):
        stamp = self.get_clock().now().to_msg()
        transforms = []
        for module in modules:
            if not module.localized:
                continue
            transform = TransformStamped()
            transform.header.stamp = stamp
            transform.header.frame_id = self._world_frame
            transform.child_frame_id = f'{self._frame_prefix}{module.id}'
            (transform.transform.translation.x,
             transform.transform.translation.y,
             transform.transform.translation.z) = (float(v) for v in module.position)
            imu = self._imus.get(module.id)
            if imu is not None and imu.calibration is not None and self._imu_alive(module.id):
                rotation = transform.transform.rotation
                rotation.x, rotation.y, rotation.z, rotation.w = (
                    float(v) for v in imu.orientation())
            else:
                transform.transform.rotation.w = 1.0
            transforms.append(transform)
        if transforms:
            self._tf_broadcaster.sendTransform(transforms)


def main(args=None):
    rclpy.init(args=args)

    state_estimator = StateEstimator()

    try:
        rclpy.spin(state_estimator)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        state_estimator.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

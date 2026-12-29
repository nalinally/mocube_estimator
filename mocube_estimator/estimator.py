"""
モジュールの位置推定.

連続位置はサーボ指令から積算し (デッドレコニング)、赤外線で隣接を受けたらその組の
面に沿ったずれを消す (面に垂直に見て面が重なるようにする)。面と面の距離は寄せない。赤外線を受けたときの格子座標も別に持つ。
ただし滑っている組が離れていく向きなら、まだ届いている受信とみなしてリセットしない。
ROS に依存しないので単体テストできる。

- 位置はモジュール中心 [m]。固定のモジュール (fixed_id) は動かさない。
  origin_id (state_estimator のパラメータ、既定は DEFAULT_ORIGIN_ID) が置かれていれば origin_id、
  まだなら anchor_id (最初に原点に置いたモジュール) を固定とみなす。
  origin_id があとから赤外線で置かれたら、原点を origin_id に移す (全員の位置と格子座標を平行移動する)
- 一度も置かれていない (赤外線で見えていない・手動設定もされていない) モジュールは
  localized = False で、積算にも接触判定にも参加しない

積算のしかた:
  推定位置から接触している組を探し、組ごとに「正の側 - 負の側」の相対速度を
  両側のサーボ指令から決める (面内で駆動していない向きは 0 = くっついたまま)。
  これを全モジュールの速度についての連立方程式にして、固定のモジュールの速度を 0 にして最小二乗で解く。
  ループ状につながっていても、複数のサーボを同時に回しても同じ式で扱える。
  面に垂直な向きは拘束されないので、軸ごとに、その軸に垂直な接触の式だけで解く。
  その式で互いの動きが決まらない塊どうしは、面に垂直な接触を最も多く保つ速さにする
  (磁石をなるべく剥がさない。同数なら ID の小さい組を保つ)。
  ただし、まだ触れておらず近づいている組 (正面から突き当たる途中) は保たず、触れるまで近づける。

画像の測定 (observe_vision) があるとき:
  動いている塊と、止まったあとの塊の位置を、動かした向きだけ画像に合わせる。
  画像で確かめている向き (measured) は、赤外線を受けても格子点に寄せない。赤外線は手前でも受かり、
  寄せると、まだ着いていないのに着いたことになるため。
"""

import bisect
from dataclasses import dataclass, field

from mocube_estimator.geometry import (
    DRIVES,
    FACE_INDEX,
    NEGATIVE_FACE,
    NORMALS,
    POSITIVE_FACE,
)
import numpy as np

SERVO_COUNT = 6
SERVO_MAX_DEG = 135.0  # mocube_bridge と同じ。これを超える指令はブリッジが捨てる

# 面に垂直な接触を「まだ触れていない」とみなすすき間 (一辺に対する割合)。これより広くて近づいている組は保たない
APPROACH_GAP = 1e-6
# 原点に置いて固定するモジュールの既定の ID. 実行時は state_estimator などのパラメータ origin_id で変えられる
DEFAULT_ORIGIN_ID = 3
# 画像の測定で直すときの値。長さは [m]、時間は [s]
VISION_SIGMA = 0.002         # 1 コマの測定のばらつき (続くコマの誤差は似るので、実際より大きめ)
VISION_GATE = 0.5            # 推定からこれ (一辺に対する割合) より離れた測定は使わない
SCALE_SIGMA = 0.1            # 動き始めの、速さの比のばらつき
SCALE_DRIFT = 0.1            # 速さの比が 1 秒で変わりうる大きさ
SCALE_RANGE = (0.0, 1.5)
VISION_HOLD_S = 1.0          # 画像で確かめてからこの時間は、確かめた位置として扱う
VISION_AGREES = 0.005        # 動かしていないモジュールは、測定との差がこれ以下なら確かめたとみなす
# 画像で測った位置どうしは、止まっているときのすき間がこれ (一辺に対する割合) 以下なら触れているとみなす
VISION_GAP = 0.04
REST_DRIFT = 0.005           # 止まったあとの位置が、惰性などで 1 秒で変わりうる大きさ
HISTORY_S = 2.0              # 遅れて届く画像と比べるために、位置を覚えておく時間


@dataclass
class ModuleEstimate:
    """1 モジュール分の推定状態."""

    id: int  # noqa: A003  (Module.msg に合わせる)
    online: bool = False
    localized: bool = False
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))  # [m]
    grid: tuple = (0, 0, 0)  # 最後に赤外線か手動設定で確定した格子座標
    grid_t: float = 0.0      # grid を確定した時刻 (UNIX time [s])
    # サーボごとに最後に届いた回転指令 [deg]。None は脱力 (止まっているとみなす)
    commands: list = field(default_factory=lambda: [None] * SERVO_COUNT)


@dataclass(frozen=True)
class Contact:
    """接触している組. upper が lower の axis 正方向側にいる."""

    lower: int
    upper: int
    axis: int


@dataclass
class Track:
    """一緒に動いている塊の、指令どおりに対する本当の速さの比と、位置と比の共分散."""

    direction: np.ndarray
    scale: float = 1.0
    covariance: np.ndarray = field(
        default_factory=lambda: np.diag([1e-3 ** 2, SCALE_SIGMA ** 2]))


class Estimator:

    def __init__(self, edge_length, speed_gain, deadband=0.0, contact_tolerance=0.1,
                 origin_id=DEFAULT_ORIGIN_ID, up_speed_ratio=1.0):
        """
        パラメータ.

        edge_length: モジュールの一辺 [m]
        speed_gain: 回転指令 1 deg あたりの相対移動速度 [m/s]
        deadband: この大きさ [deg] 以下の指令は止まっているとみなす
        contact_tolerance: 接触判定の許容 (一辺に対する割合)。
          面どうしの距離のずれがこれ以下で、面内の重なりがこれ以上なら接触とみなす
        origin_id: 原点に置いて固定するモジュールの ID
        up_speed_ratio: 床に対して上がるモジュールの、本当の速さ / 指令どおりの速さ。荷重で遅くなる分
        """
        self.edge_length = edge_length
        self.speed_gain = speed_gain
        self.deadband = deadband
        self.up_speed_ratio = up_speed_ratio
        self._grounded = None  # 上下に動き始めたときに床に載っていた ID の集合
        self.contact_tolerance = contact_tolerance
        self.modules = {}
        self.origin_id = origin_id
        # origin_id が置かれていないあいだ固定とみなすモジュール (place_anchor で決める)
        self.anchor_id = origin_id
        self.tracks = {}     # 動いている塊 (ID の frozenset) -> Track
        self.resting = {}    # 最後に動いて止まった塊 (ID の frozenset) -> Track
        self.measured = {}   # ID -> 画像で最後に確かめた時刻 [x, y, z] (確かめていなければ 0)
        self._touching = set()  # 最後に止まっていたとき、測った位置で触れていた組
        self._clock = None   # step に最後に渡された now
        self._history = []   # (時刻, {ID: 位置})。画像の測定を使うときだけ (step に now を渡す)

    @property
    def fixed_id(self):
        """動かさないモジュールの ID. origin_id が置かれていれば origin_id、まだなら anchor_id."""
        fixed = self.modules.get(self.origin_id)
        if fixed is not None and fixed.localized:
            return self.origin_id
        return self.anchor_id

    # ------------------------------------------------------------
    # 入力
    # ------------------------------------------------------------

    def _get(self, module_id):
        module = self.modules.get(module_id)
        if module is None:
            module = ModuleEstimate(module_id)
            self.modules[module_id] = module
        return module

    def update_modules(self, modules):
        """(id, online) の一覧で、知っているモジュールとオンライン状態を更新する."""
        for module_id, online in modules:
            self._get(module_id).online = online

    def set_grid_positions(self, positions, stamp):
        """{id: (x, y, z)} の格子座標に置く (手動設定・初期配置). 知らない ID も作る."""
        for module_id, grid in positions.items():
            module = self._get(module_id)
            module.localized = True
            module.grid = tuple(int(v) for v in grid)
            module.grid_t = stamp
            module.position = np.array(module.grid, dtype=float) * self.edge_length

    def place_anchor(self, stamp):
        """
        まだ何も置かれていなければ、オンラインのモジュールを 1 台原点に置いて固定にする.

        origin_id がオンラインなら origin_id、いなければ ID の一番小さいもの。置いた ID を返す (置かなければ None)。
        """
        if any(m.localized for m in self.modules.values()):
            return None
        online = sorted(m.id for m in self.modules.values() if m.online)
        if not online:
            return None
        anchor_id = self.origin_id if self.origin_id in online else online[0]
        self.anchor_id = anchor_id
        self.set_grid_positions({anchor_id: (0, 0, 0)}, stamp)
        return anchor_id

    def set_servo(self, module_id, servo, angle):
        """
        サーボ指令を受ける. angle は回転指令 [deg]、None は脱力.

        実際には届かない指令 (知らない・オフラインのモジュール宛て、範囲外) は無視して False を返す。
        """
        module = self.modules.get(module_id)
        if module is None or not module.online:
            return False
        if not 0 <= servo < SERVO_COUNT:
            return False
        if angle is not None and not -SERVO_MAX_DEG <= angle <= SERVO_MAX_DEG:
            return False
        module.commands[servo] = angle
        return True

    def free_module(self, module_id):
        """モジュールの全サーボの脱力指令を受ける."""
        module = self.modules.get(module_id)
        if module is None or not module.online:
            return False
        module.commands = [None] * SERVO_COUNT
        return True

    def observe(self, observer_id, face, sender_id, stamp):
        """
        observer_id の face 面の受信器が sender_id のビーコンを受けた.

        sender を observer の face 側 1 マス隣に、面に沿った向きだけ揃える。
        面に垂直な向き (面と面の距離) は寄せない。法線の向きが違う別の接触の受信が揃えるため。
        どちらも置かれていないなどで今は反映できないとき False (あとで再試行してよい)。
        滑って離れていく組の受信は位置を戻さず、受け取り済みとして True を返す。
        """
        if observer_id == sender_id:
            return False
        observer = self.modules.get(observer_id)
        sender = self.modules.get(sender_id)
        if observer is None or sender is None:
            return False
        if not observer.localized and not sender.localized:
            return False

        normal = NORMALS[FACE_INDEX[face]]
        step = normal.astype(int)

        if not sender.localized:
            self._place(sender, observer, step, stamp)
            return True
        if not observer.localized:
            self._place(observer, sender, -step, stamp)
            return True

        # observer から見た sender の、面に沿ったずれを消す。固定のモジュールを含まない側の塊を動かす
        delta = observer.position + normal * self.edge_length - sender.position
        delta[int(np.argmax(np.abs(normal)))] = 0.0
        velocities = self.velocities()
        if np.dot(delta, velocities[sender_id] - velocities[observer_id]) < 0.0:
            return True
        sender_side, observer_side = self._split(observer_id, sender_id)
        ring = sender_side is None
        if ring:
            # ループの中の組なので塊に分けられない。どちらか 1 台だけ動かす
            sender_side, observer_side = {sender_id}, {observer_id}
        observer_is_faster = (np.linalg.norm(velocities[observer_id])
                              > np.linalg.norm(velocities[sender_id]))
        if self.fixed_id in sender_side or (ring and observer_is_faster):
            moved, partner, anchor, delta = observer_side, observer, sender, -delta
        else:
            moved, partner, anchor = sender_side, sender, observer
        if ring:
            # 動かす 1 台にだけつながってぶら下がっている塊も一緒に動かす (置いていくとずれが残る)
            moved = moved | self._hanging(partner.id, anchor.id)

        # 画像で確かめている向きは、赤外線より画像を信じて動かさない
        for axis in range(3):
            if any(self.is_measured(module_id, axis) for module_id in moved):
                delta[axis] = 0.0
        for module_id in moved:
            self.modules[module_id].position = self.modules[module_id].position + delta
        # 面と面の距離は寄せていないので、離れたまま受かったときは 1 マス隣と決めつけず位置から丸める
        gap = np.rint((partner.position - anchor.position) / self.edge_length)
        partner.grid = tuple(int(v) for v in np.add(anchor.grid, gap))
        for module_id in moved:
            module = self.modules[module_id]
            offset = np.rint((module.position - partner.position) / self.edge_length)
            module.grid = tuple(int(v) for v in np.add(partner.grid, offset))
            module.grid_t = stamp
        return True

    def _place(self, module, anchor, step, stamp):
        """置かれていない module を anchor から step マスの位置に置く."""
        module.localized = True
        module.position = anchor.position + step * self.edge_length
        module.grid = tuple(int(v) for v in np.add(anchor.grid, step))
        module.grid_t = stamp
        if module.id == self.origin_id and self.anchor_id != self.origin_id:
            self._move_origin_to(module)

    def _move_origin_to(self, origin):
        """置かれている全員の位置と格子座標を、origin が原点に来るよう平行移動する."""
        position, grid = origin.position.copy(), origin.grid
        for module in self.modules.values():
            if module.localized:
                module.position = module.position - position
                module.grid = tuple(int(v) for v in np.subtract(module.grid, grid))
        self.anchor_id = origin.id

    def _hanging(self, module_id, other_id):
        """
        module_id を除くと、固定のモジュールと other_id のどちらともつながらなくなる塊 (ID の集合).

        module_id を通してしか残りとつながっていない、ぶら下がっている部分。
        """
        adjacency = {}
        for contact in self.find_contacts():
            if module_id in (contact.lower, contact.upper):
                continue
            adjacency.setdefault(contact.lower, set()).add(contact.upper)
            adjacency.setdefault(contact.upper, set()).add(contact.lower)
        reached = set()
        stack = [i for i in (self.fixed_id, other_id) if i != module_id]
        reached.update(stack)
        while stack:
            for neighbor in adjacency.get(stack.pop(), ()):
                if neighbor not in reached:
                    reached.add(neighbor)
                    stack.append(neighbor)
        localized = {m.id for m in self.modules.values() if m.localized}
        return localized - reached - {module_id}

    def _split(self, a, b):
        """
        a-b の接触を除いた接触グラフで、b 側と a 側の塊 (ID の集合) を返す.

        除いてもつながっている (ループになっている) ときは (None, None)。
        """
        adjacency = {}
        for contact in self.find_contacts():
            if {contact.lower, contact.upper} == {a, b}:
                continue
            adjacency.setdefault(contact.lower, set()).add(contact.upper)
            adjacency.setdefault(contact.upper, set()).add(contact.lower)

        def component(start):
            seen = {start}
            stack = [start]
            while stack:
                for neighbor in adjacency.get(stack.pop(), ()):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            return seen

        b_side = component(b)
        if a in b_side:
            return None, None
        return b_side, component(a)

    # ------------------------------------------------------------
    # 積算
    # ------------------------------------------------------------

    def find_contacts(self):
        """推定位置から、面どうしが接している組を探す."""
        localized = [m for m in self.modules.values() if m.localized]
        tolerance = self.contact_tolerance * self.edge_length
        contacts = []
        for i, first in enumerate(localized):
            for second in localized[i + 1:]:
                d = second.position - first.position
                for axis in range(3):
                    others = [k for k in range(3) if k != axis]
                    if abs(abs(d[axis]) - self.edge_length) > tolerance:
                        continue
                    if any(abs(d[k]) > self.edge_length - tolerance for k in others):
                        continue
                    if d[axis] > 0:
                        contacts.append(Contact(first.id, second.id, axis))
                    else:
                        contacts.append(Contact(second.id, first.id, axis))
                    break
        return contacts

    def speed(self, module_id, servo):
        """サーボの回転指令から、そのサーボが生む相対移動の速さ [m/s] (符号つき)."""
        module = self.modules[module_id]
        angle = module.commands[servo]
        if angle is None or not module.online or abs(angle) <= self.deadband:
            return 0.0
        return self.speed_gain * angle

    def relative_velocity(self, contact):
        """接触している組の、lower に対する upper の速度 [m/s]."""
        lower_face = POSITIVE_FACE[contact.axis]
        upper_face = NEGATIVE_FACE[contact.axis]
        # upper のサーボは lower を upper に対して動かすので、符号が逆になる
        return (self.speed(contact.lower, lower_face) * DRIVES[lower_face]
                - self.speed(contact.upper, upper_face) * DRIVES[upper_face])

    def velocities(self):
        """{id: 速度 [m/s]} を最小二乗で解く. 固定のモジュール (fixed_id) は 0."""
        ids = [m.id for m in self.modules.values() if m.localized]
        if not ids:
            return {}
        contacts = self.find_contacts()
        fixed_id = self.fixed_id
        free_ids = [i for i in ids if i != fixed_id]
        result = {i: np.zeros(3) for i in ids}
        if not contacts or not free_ids:
            return result

        column = {module_id: k for k, module_id in enumerate(free_ids)}
        incidence = np.zeros((len(contacts), len(free_ids)))
        target = np.zeros((len(contacts), 3))
        for row, contact in enumerate(contacts):
            if contact.upper in column:
                incidence[row, column[contact.upper]] = 1.0
            if contact.lower in column:
                incidence[row, column[contact.lower]] = -1.0
            target[row] = self.relative_velocity(contact)

        for axis in range(3):
            in_plane = [row for row, contact in enumerate(contacts) if contact.axis != axis]
            # どこにも接していない塊は解が決まらないので、lstsq の最小ノルム解 (=止まっている) になる
            solution, *_ = np.linalg.lstsq(
                incidence[in_plane], target[in_plane, axis], rcond=None)
            speeds = {i: solution[k] for i, k in column.items()}
            speeds[fixed_id] = 0.0
            in_plane = [c for c in contacts if c.axis != axis]
            normal = [c for c in contacts if c.axis == axis]
            # まず触れている組だけを保って速さを決め、その速さで、離れている組が近づくかを見る。
            # 近づく組 (正面から突き当たる途中) は保たず、触れるまで近づける。それ以外は今までどおり保つ
            touching = [c for c in normal if not self._apart(c)]
            trial = dict(speeds)
            self._keep_normal_contacts(trial, fixed_id, in_plane, touching)
            kept = [c for c in normal if not (self._apart(c) and self._closing(c, trial))]
            self._keep_normal_contacts(speeds, fixed_id, in_plane, kept)
            for module_id in free_ids:
                result[module_id][axis] = speeds[module_id]
        return result

    def _apart(self, contact):
        """面に垂直な向きで、すき間が APPROACH_GAP より広い (まだ触れていない) 組か."""
        lower = self.modules[contact.lower]
        upper = self.modules[contact.upper]
        gap = (upper.position[contact.axis] - lower.position[contact.axis]) - self.edge_length
        return gap > APPROACH_GAP * self.edge_length and contact not in self._touching

    @staticmethod
    def _closing(contact, speeds):
        """Speeds の速さで、その組が近づいているか."""
        return speeds.get(contact.upper, 0.0) - speeds.get(contact.lower, 0.0) < -1e-12

    @staticmethod
    def _keep_normal_contacts(speeds, fixed_id, in_plane, normal):
        """
        面内の接触でつながる塊ごとに speeds をずらし、面に垂直な接触をなるべく保つ.

        固定のモジュールの塊から順に、決まった塊と接している塊の速さを多数決で決める。
        ただし、触れている面どうしがめり込む向きに動くずらし方は避ける (離れるほうを選ぶ)。
        """
        group = {module_id: module_id for module_id in speeds}

        def find(module_id):
            while group[module_id] != module_id:
                module_id = group[module_id]
            return module_id

        for contact in in_plane:
            if contact.lower in group and contact.upper in group:
                group[find(contact.lower)] = find(contact.upper)

        settled = {find(fixed_id)}
        ordered = sorted(normal, key=lambda c: (c.lower, c.upper))
        while True:
            votes = {}
            for contact in ordered:
                lower, upper = find(contact.lower), find(contact.upper)
                if (lower in settled) == (upper in settled):
                    continue
                # 決まっていない塊をいくらずらせば、この接触の相対速度が 0 になるか
                difference = speeds[contact.lower] - speeds[contact.upper]
                shift = difference if lower in settled else -difference
                moving = upper if lower in settled else lower
                key = round(shift, 9)
                count = votes.setdefault(moving, {}).get(key, 0)
                votes[moving][key] = count + 1
            if not votes:
                return
            moving = next(iter(votes))

            def presses(shift):
                # このずらし方で、決まった塊と触れている面がめり込む向き (近づく向き) に動く数
                count = 0
                for contact in ordered:
                    lower, upper = find(contact.lower), find(contact.upper)
                    if {lower, upper} & {moving} and (lower in settled or upper in settled):
                        upper_speed = speeds[contact.upper] + (shift if upper == moving else 0.0)
                        lower_speed = speeds[contact.lower] + (shift if lower == moving else 0.0)
                        count += upper_speed - lower_speed < -1e-12
                return count

            # 面はめり込めないので、めり込む数の少ないずらし方を選び、その中で票の多いものにする
            shift = min(votes[moving], key=lambda k: (presses(k), -votes[moving][k]))
            for module_id in speeds:
                if find(module_id) == moving:
                    speeds[module_id] += shift
            settled.add(moving)

    def _loaded(self, velocities):
        """
        床に対して上がるモジュールを up_speed_ratio 倍に遅くした速度を返す.

        固定のモジュールのほうが上がる手では、ほかが下がる速度になっているので、床に対する速度に直して決める。
        床に載っているモジュールは下がれないので、その中でいちばん低い速度のものが止まっているとみなす。
        どれが床に載っているかは動き始めに決める (下りる途中で床に近づいても変えない)。
        """
        if all(abs(v[2]) <= 1e-9 for v in velocities.values()):
            self._grounded = None
            return velocities
        if self._grounded is None:
            heights = {i: self.modules[i].position[2] for i in velocities}
            floor = min(heights.values()) + self.edge_length / 4
            self._grounded = {i for i, z in heights.items() if z < floor}
        base = min((velocities[i][2] for i in self._grounded if i in velocities), default=0.0)
        rising = {i: v[2] - base for i, v in velocities.items()}
        actual = {i: v * self.up_speed_ratio if v > 0.0 else v for i, v in rising.items()}
        fixed = actual.get(self.fixed_id, 0.0)
        return {i: np.array([v[0], v[1], actual[i] - fixed]) for i, v in velocities.items()}

    def step(self, dt, now=None):
        """時間 dt [s] だけ位置を進める. now (今の時刻) は observe_vision を使うときに渡す."""
        self._clock = now
        groups = {}
        for module_id, velocity in self._loaded(self.velocities()).items():
            if np.linalg.norm(velocity) > 1e-9:
                groups.setdefault(tuple(np.round(velocity, 9)), []).append(module_id)
        tracks = {}
        for velocity, ids in groups.items():
            velocity = np.array(velocity)
            speed = np.linalg.norm(velocity)
            direction = velocity / speed
            track = self.tracks.get(frozenset(ids))
            if track is None or np.dot(track.direction, direction) < 0.99:
                track = Track(direction)
            tracks[frozenset(ids)] = track
            change = np.array([[1.0, speed * dt], [0.0, 1.0]])
            track.covariance = change @ track.covariance @ change.T
            track.covariance[1, 1] += SCALE_DRIFT ** 2 * dt
            for module_id in ids:
                module = self.modules[module_id]
                module.position = module.position + velocity * track.scale * dt
        if tracks:
            self.resting = {}
        else:
            self._touching = self._measured_touching()
            for ids, track in self.tracks.items():
                # 惰性で進む分などを直し続ける。速さの比は、もう位置から直さない
                variance = max(track.covariance[0, 0], 1e-3 ** 2)
                self.resting[ids] = Track(
                    track.direction, track.scale, np.diag([variance, 0.0]))
            for track in self.resting.values():
                track.covariance[0, 0] += REST_DRIFT ** 2 * dt
        self.tracks = tracks
        if now is not None:
            self._history.append(
                (now, {m.id: m.position for m in self.modules.values() if m.localized}))
            while self._history[0][0] < now - HISTORY_S:
                self._history.pop(0)

    # ------------------------------------------------------------
    # 画像の測定
    # ------------------------------------------------------------

    def _measured_touching(self):
        """
        止まっている今、触れているとみなす組.

        画像で測った位置には 1 mm ほどの誤差があり、触れていてもすき間があるように見える。
        動いて近づいてくる組は、触れるまで触れたとみなさないよう、止まっているときにだけ調べる。
        """
        found = set()
        for c in self.find_contacts():
            gap = (self.modules[c.upper].position[c.axis] - self.modules[c.lower].position[c.axis]
                   - self.edge_length)
            if gap <= VISION_GAP * self.edge_length and (
                    self.is_measured(c.lower, c.axis) or self.is_measured(c.upper, c.axis)):
                found.add(c)
        return found

    def is_measured(self, module_id, axis):
        """その向きの位置を、最近 (VISION_HOLD_S 以内に) 画像で確かめたか."""
        stamps = self.measured.get(module_id)
        return (self._clock is not None and stamps is not None
                and self._clock - stamps[axis] <= VISION_HOLD_S)

    def _note_measured(self, module_id, axes, stamp):
        stamps = self.measured.setdefault(module_id, [0.0, 0.0, 0.0])
        for axis in np.flatnonzero(axes):
            stamps[axis] = max(stamps[axis], float(stamp))

    def _positions_at(self, stamp):
        """覚えている中で stamp にいちばん近い時刻の {ID: 位置}. 範囲の外なら None."""
        if not self._history or not (
                self._history[0][0] - 0.05 <= stamp <= self._history[-1][0] + 0.05):
            return None
        times = [t for t, _ in self._history]
        i = bisect.bisect_left(times, stamp)
        near = min((k for k in (i - 1, i) if 0 <= k < len(times)),
                   key=lambda k: abs(times[k] - stamp))
        return self._history[near][1]

    def observe_vision(self, stamp, positions):
        """
        画像で測った位置で、動いている塊と止まったあとの塊を直す. 直した塊の数を返す.

        stamp: 撮った時刻。遅れて届いても、その時刻の推定と比べる
        positions: {ID: 位置 [m]}。原点はどこでもよい (固定のモジュールとの差だけを使う)。
          測れない向きの値は nan。固定のモジュールが写っていなければ何もしない
        直すのは動かした向きだけ。動かしていないモジュールは、押されて一時的に動いても直さず、
        測定と合っているか (measured) だけを見る。
        """
        past = self._positions_at(stamp)
        fixed_id = self.fixed_id
        if past is None or fixed_id not in positions or fixed_id not in past:
            return 0
        for i in set(positions) & set(past):
            error = (np.subtract(positions[i], positions[fixed_id]) - (past[i] - past[fixed_id]))
            self._note_measured(i, np.abs(error) <= VISION_AGREES, stamp)  # nan は False になる
        corrected = 0
        for ids, track in {**self.resting, **self.tracks}.items():
            seen = [i for i in ids if i in positions and i in past]
            axes = np.abs(track.direction) > 1e-6
            errors = [np.dot((np.subtract(positions[i], positions[fixed_id])
                              - (past[i] - past[fixed_id]))[axes], track.direction[axes])
                      for i in seen]
            errors = [e for e in errors if abs(e) < VISION_GATE * self.edge_length]  # nan も除く
            if not errors:
                continue
            error = float(np.mean(errors))
            covariance = track.covariance
            gain = covariance[:, 0] / (covariance[0, 0] + VISION_SIGMA ** 2)
            track.covariance = covariance - np.outer(gain, covariance[0])
            track.scale = float(np.clip(track.scale + gain[1] * error, *SCALE_RANGE))
            shift = track.direction * gain[0] * error
            for module_id in ids:
                self._note_measured(module_id, axes, stamp)
                self.modules[module_id].position = self.modules[module_id].position + shift
            # 次に届く画像も過去の位置と比べるので、覚えている位置も同じだけ直す
            self._history = [
                (t, {i: p + shift if i in ids else p for i, p in known.items()})
                for t, known in self._history]
            corrected += 1
        return corrected


def parse_grid_positions(data):
    """
    読み込んだ {id: [x, y, z]} (YAML など) を検査して {int: (int, int, int)} にする.

    形式がおかしければ ValueError。
    """
    if not isinstance(data, dict):
        raise ValueError('expected a mapping of id -> [x, y, z]')
    positions = {}
    for key, value in data.items():
        try:
            module_id = int(key)
        except (TypeError, ValueError):
            raise ValueError(f'bad module id: {key!r}') from None
        if (not isinstance(value, (list, tuple)) or len(value) != 3
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
            raise ValueError(f'ID {module_id}: expected [x, y, z] integers, got {value!r}')
        positions[module_id] = tuple(value)
    return positions

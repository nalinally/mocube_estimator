"""
床に対して、実際に止まっている側はどちらかを決める. ROS に依存しない.

推定の座標は原点のモジュール (固定のモジュール) から見た相対的な位置なので、原点のモジュール自身が動く手では、
ほかの全員が逆に動くことになる (ID1 が上がる手なら、ほかが床の下へ下がる)。推定と手の実行はそれで困らないが、
上向きに動く (荷重で遅くなる) のはどちらかを決めるときと、カメラと RViz では、床に対する動きが要る。

止まっている側の決まり (stays):
- 床にいる側が 1 つなら、その側
- 両方が床にいる上下の手では、上がらない側
- 両方が床にいる横の手では、実際にどちらが滑るかは決まらないので、台数の多い側 (同じなら座標が変わらない側)
"""

import numpy as np

MOVED_CELLS = 0.02    # これだけずれたら、動いているとみなす [マス]
ON_GRID_CELLS = 0.1   # 全員が格子点からこれ以内なら、手が終わったとみなす [マス]


def stays(cells, moving, step):
    """
    床に対して止まっている側の ID の集合を返す.

    cells: 動く前の {ID: 格子座標}。いちばん低い段が床に載っているとみなす
    moving: 座標が step の向きに変わる ID の並び (残りの座標は変わらない)
    """
    moving = set(moving) & set(cells)
    still = set(cells) - moving
    floor = min(c[2] for c in cells.values())
    grounded = {i for i, c in cells.items() if c[2] == floor}
    if not moving & grounded:
        return still
    if not still & grounded:
        return moving
    if abs(step[2]) > max(abs(step[0]), abs(step[1])):
        return still if step[2] > 0 else moving
    return moving if len(moving) > len(still) else still


class GroundFrame:
    """推定の位置を、床に対する位置に直すためのずれを求め続ける (表示用)."""

    def __init__(self, edge_length):
        self._edge = edge_length
        self._rest = {}           # ID -> 最後に全員が止まっていた格子点
        self._base = np.zeros(2)  # そのときの x, y のずれ [マス]

    def update(self, positions):
        """推定の位置 {ID: (x, y, z) [m]} を受け、床に対する位置にするために足すずれ [m] を返す."""
        cells = {i: np.asarray(p, dtype=float) / self._edge for i, p in positions.items()}
        if not cells:
            return np.zeros(3)
        self._rest = {i: self._rest.get(i, tuple(int(v) for v in np.rint(c)))
                      for i, c in cells.items()}
        shift = {i: c - self._rest[i] for i, c in cells.items()}
        side = self._staying(shift)
        slide = np.mean([shift[i][:2] for i in side], axis=0) if side else np.zeros(2)
        offset = np.append(self._base - slide, -min(c[2] for c in cells.values()))
        grid = {i: tuple(int(v) for v in np.rint(c)) for i, c in cells.items()}
        if grid != self._rest and all(
                np.abs(c - grid[i]).max() < ON_GRID_CELLS for i, c in cells.items()):
            if side:
                self._base = self._base - np.rint(slide)
            self._rest = grid
        return offset * self._edge

    def _staying(self, shift):
        """止まっている側. 誰も動いていなければ空."""
        largest = max(shift.values(), key=lambda s: np.linalg.norm(s))
        size = np.linalg.norm(largest)
        if size < MOVED_CELLS:
            return set()
        moving = {i for i, s in shift.items() if np.dot(s, largest) > 0.5 * size ** 2}
        return stays(self._rest, moving, largest)

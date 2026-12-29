"""
UNIX 時刻を、飛ばない時計 (time.monotonic) の時刻に直す.

WSL の UNIX 時刻は、時刻合わせのたびに後ろへ飛ぶことがある (2026-12-29 に、約 31 秒ごとに 0.7 秒)。
メッセージの時刻は UNIX 時刻のままにして、受けた側が「何秒前のことか」に直して使う。
"""

import time

MAX_AGE = 1.0      # 届いたばかりのはずのメッセージが、これより古ければ時計が飛んだとみなす [s]
FUTURE_AGE = 0.05  # これより未来なら、時計が飛んだとみなす [s]


def to_steady(stamp, unix_now=None, steady_now=None):
    """たった今届いたメッセージの UNIX 時刻 stamp を、飛ばない時計の時刻に直す. 時計が飛んだら None."""
    unix_now = time.time() if unix_now is None else unix_now
    steady_now = time.monotonic() if steady_now is None else steady_now
    age = unix_now - stamp
    return steady_now - age if -FUTURE_AGE <= age <= MAX_AGE else None


class SteadyReceptions:
    """
    赤外線の受信時刻を、飛ばない時計の時刻に直して持つ.

    受信器の値は次に受けるまで同じ時刻のまま届き続けるので、値が変わったときだけ直し、あとは覚えておく。
    """

    def __init__(self):
        self._seen = {}  # キー -> (送信元, UNIX 時刻, 飛ばない時計の時刻)

    def update(self, receptions, unix_now=None, steady_now=None):
        """{キー: (送信元, UNIX 時刻)} を {キー: (送信元, 飛ばない時計の時刻)} にする."""
        unix_now = time.time() if unix_now is None else unix_now
        steady_now = time.monotonic() if steady_now is None else steady_now
        for key, (sender, stamp) in receptions.items():
            last = self._seen.get(key)
            if last is None:  # 初めて見た値は、前に受けたものかもしれないので古さを残す
                steady = steady_now - max(unix_now - stamp, 0.0)
            elif last[:2] == (sender, stamp):
                continue
            else:
                steady = to_steady(stamp, unix_now, steady_now) or steady_now
            self._seen[key] = (sender, stamp, steady)
        return {key: (self._seen[key][0], self._seen[key][2]) for key in receptions}

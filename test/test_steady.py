from mocube_estimator.steady import SteadyReceptions, to_steady
import pytest


def test_age_is_kept():
    assert to_steady(1000.0, 1000.03, 50.0) == pytest.approx(49.97)


def test_a_clock_step_between_stamp_and_arrival_is_dropped():
    assert to_steady(1000.0, 999.3, 50.0) is None
    assert to_steady(1000.0, 1032400.0, 50.0) is None


def test_old_reception_stays_old_after_the_clock_steps_back():
    receptions = SteadyReceptions()
    key = (2, 'f')
    assert receptions.update({key: (1, 990.0)}, 1000.0, 50.0) == {key: (1, 40.0)}
    first = receptions.update({key: (1, 1000.5)}, 1000.5, 50.5)
    # 0.7 秒戻っても、同じ受信は同じ時刻のまま
    assert receptions.update({key: (1, 1000.5)}, 999.9, 50.6) == first == {key: (1, 50.5)}
    # 戻ったあとの受信は、UNIX 時刻では前でも、新しいものとして扱う
    assert receptions.update({key: (1, 1000.0)}, 1000.0, 50.7)[key][1] == pytest.approx(50.7)

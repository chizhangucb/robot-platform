import pytest

from rplat.data.ringbuffer import RingBuffer


def test_keeps_the_newest_samples_and_drops_the_oldest():
    r = RingBuffer(3)
    for t in range(5):
        assert r.push(t * 10, f"s{t}")
    assert len(r) == 3 and r.latest() == (40, "s4")
    assert r.last_n(2) == [(30, "s3"), (40, "s4")] and [t for t, _ in r.last_n(10)] == [20, 30, 40]


def test_max_age_drops_samples_behind_the_newest():
    r = RingBuffer(100, max_age_ns=25)
    for t in (0, 10, 20, 30, 60):
        r.push(t, t)
    assert [t for t, _ in r.last_n(10)] == [60]
    r.push(70, 70)
    assert [t for t, _ in r.last_n(10)] == [60, 70]


def test_age_and_at():
    r = RingBuffer(10)
    assert r.latest() is None and r.age_ns(5) is None and r.at(5) is None
    for t in (10, 20, 30):
        r.push(t, t)
    assert r.age_ns(35) == 5
    assert r.at(25) == (20, 20) and r.at(30) == (30, 30) and r.at(9) is None and r.at(1000) == (30, 30)


def test_history_is_spaced_and_never_repeats_what_it_does_not_have():
    r = RingBuffer(50)
    for i in range(10):
        r.push(i * 33, i)
    assert r.history(3, 33) == [(231, 7), (264, 8), (297, 9)]
    assert [v for _, v in r.history(3, 66)] == [5, 7, 9]
    assert [v for _, v in r.history(3, 66, t_ns=200)] == [2, 4, 6]
    assert [v for _, v in r.history(2, 40, t_ns=100)] == [1, 3]
    assert [v for _, v in r.history(1, 33)] == [9]
    assert r.history(11, 33) is None  # reaches back past the first sample
    assert r.history(2, 40, t_ns=10) is None


def test_a_sample_older_than_the_newest_is_refused_and_counted():
    r = RingBuffer(5)
    r.push(10, "a")
    r.push(20, "b")
    assert r.push(15, "late") is False and r.dropped_out_of_order == 1
    assert r.last_n(5) == [(10, "a"), (20, "b")]
    assert r.push(20, "same time") is True


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        RingBuffer(0)
    r = RingBuffer(2)
    with pytest.raises(ValueError):
        r.history(0, 1)
    with pytest.raises(ValueError):
        r.history(2, 0)
    with pytest.raises(ValueError):
        r.last_n(0)

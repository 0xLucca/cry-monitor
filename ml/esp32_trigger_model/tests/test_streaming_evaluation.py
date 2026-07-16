import numpy as np

from evaluate_streaming import (
    apply_refractory,
    candidate_mask,
    detected_events,
    merge_intervals,
)


def test_merge_intervals_supports_episode_gap():
    events = [(0.0, 1.0), (1.5, 2.0), (4.0, 5.0)]
    assert merge_intervals(events, max_gap=1.0) == ((0.0, 2.0), (4.0, 5.0))


def test_temporal_candidate_policies():
    scores = np.asarray([0.2, 0.8, 0.9, 0.1, 0.9])
    assert candidate_mask(scores, 0.5, "single").tolist() == [False, True, True, False, True]
    assert candidate_mask(scores, 0.5, "consecutive2").tolist() == [False, False, True, False, False]
    assert candidate_mask(scores, 0.5, "two_of_three").tolist() == [False, False, True, True, True]


def test_candidate_policy_applies_gate_before_temporal_logic():
    scores = np.asarray([0.8, 0.9, 0.9])
    gate = np.asarray([True, False, True])
    assert candidate_mask(scores, 0.5, "consecutive2", gate_mask=gate).tolist() == [False, False, False]


def test_refractory_selects_first_candidate_in_each_period():
    ends = np.asarray([1.0, 1.25, 1.5, 5.0, 5.25])
    candidates = np.asarray([False, True, True, True, True])
    assert apply_refractory(ends, candidates, refractory_s=3.0).tolist() == [1, 3]


def test_event_detection_requires_minimum_overlap():
    events = [(1.0, 2.0), (4.0, 5.0)]
    starts = np.asarray([0.0, 3.75])
    ends = np.asarray([1.1, 4.75])
    detected, latencies = detected_events(events, starts, ends)
    assert detected == 1
    assert latencies == [0.75]

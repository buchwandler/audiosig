from __future__ import annotations

import numpy as np
import pytest

from audiosig import (
    AudioShapeError,
    AudioSignalError,
    InvalidParameterError,
    analyze_terminal_padding,
    find_smooth_cut_point,
)
from audiosig._validation import _ARRAY_CHUNK_SIZE, _iter_array_chunks


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_silence_chooses_anchor(dtype: type[np.floating]) -> None:
    audio = np.zeros(500, dtype=dtype)

    cut = find_smooth_cut_point(audio, start=100, end=300, anchor=220, window_length=32)

    assert cut == 220
    assert isinstance(cut, int)


@pytest.mark.parametrize("anchor, expected", [(20, 100), (400, 299)])
def test_silence_with_external_anchor_chooses_nearest_legal_sample(
    anchor: int, expected: int
) -> None:
    audio = np.zeros(500, dtype=np.float32)

    assert find_smooth_cut_point(audio, start=100, end=300, anchor=anchor) == expected


@pytest.mark.quality
def test_near_zero_waveform_boundary_beats_high_amplitude_anchor() -> None:
    sample_count = 400
    phase = np.linspace(0.0, 8.0 * np.pi, sample_count, endpoint=False)
    audio = np.sin(phase).astype(np.float64)
    anchor = 75

    cut = find_smooth_cut_point(audio, start=40, end=140, anchor=anchor, window_length=9)
    anchor_amplitude = max(abs(audio[anchor - 1]), abs(audio[anchor]))
    cut_amplitude = max(abs(audio[cut - 1]), abs(audio[cut]))

    assert 40 <= cut < 140
    assert cut_amplitude < anchor_amplitude
    assert cut == find_smooth_cut_point(audio, start=40, end=140, anchor=anchor, window_length=9)


@pytest.mark.quality
def test_energy_valley_is_preferred_to_high_energy_region() -> None:
    audio = np.ones(320, dtype=np.float64)
    audio[160:260] = 0.05

    cut = find_smooth_cut_point(audio, start=100, end=280, anchor=210, window_length=24)

    assert 160 <= cut < 260


@pytest.mark.quality
@pytest.mark.parametrize(
    "fixture",
    ["steady_tone", "amplitude_modulated_tone", "harmonic_mixture", "noise", "transient"],
)
def test_representative_quality_fixtures_produce_finite_legal_boundaries(
    fixture: str,
) -> None:
    sample = np.arange(320, dtype=np.float64)
    tone = np.sin(2.0 * np.pi * 7.0 * sample / 320.0)
    if fixture == "steady_tone":
        audio = tone
    elif fixture == "amplitude_modulated_tone":
        audio = (0.2 + 0.8 * (0.5 + 0.5 * tone)) * tone
    elif fixture == "harmonic_mixture":
        audio = tone + 0.4 * np.sin(2.0 * np.pi * 19.0 * sample / 320.0)
    elif fixture == "noise":
        audio = np.random.default_rng(20260914).standard_normal(sample.size)
    else:
        audio = np.zeros(sample.size, dtype=np.float64)
        audio[157:163] = 1.0

    cut = find_smooth_cut_point(audio, start=80, end=240, anchor=160, window_length=24)
    repeat = find_smooth_cut_point(audio, start=80, end=240, anchor=160, window_length=24)

    assert isinstance(cut, int)
    assert 80 <= cut < 240
    assert cut == repeat


def test_continuous_non_silent_signal_still_returns_a_legal_cut() -> None:
    sample = np.arange(800, dtype=np.float64)
    audio = np.sin(2.0 * np.pi * 220.0 * sample / 24_000.0)

    cut = find_smooth_cut_point(audio, start=100, end=700, anchor=420)

    assert isinstance(cut, int)
    assert 100 <= cut < 700


def test_multichannel_scoring_is_conservative() -> None:
    audio = np.zeros((2, 220), dtype=np.float32)
    audio[1, 90] = 1.0

    cut = find_smooth_cut_point(audio, start=60, end=140, anchor=90, window_length=16)

    assert cut != 90
    assert 60 <= cut < 140


def test_axis_support_matches_channels_first_and_samples_first() -> None:
    channels_first = np.zeros((2, 220), dtype=np.float64)
    channels_first[0, 90] = 1.0
    samples_first = channels_first.T

    first = find_smooth_cut_point(channels_first, start=60, end=140, anchor=90, axis=1)
    second = find_smooth_cut_point(samples_first, start=60, end=140, anchor=90, axis=0)

    assert first == second


def test_input_is_not_modified() -> None:
    audio = np.linspace(-1.0, 1.0, 200, dtype=np.float64)
    original = audio.copy()

    find_smooth_cut_point(audio, start=20, end=180, anchor=100)

    np.testing.assert_array_equal(audio, original)


def test_short_legal_interval_returns_a_cut() -> None:
    audio = np.sin(np.arange(32, dtype=np.float32))

    cut = find_smooth_cut_point(audio, start=7, end=8, anchor=100, window_length=1000)

    assert cut == 7


def test_empty_audio_has_explicit_none_contract() -> None:
    assert find_smooth_cut_point(np.empty(0, dtype=np.float32), start=0, end=0) is None


@pytest.mark.parametrize(
    "audio, kwargs, exception",
    [
        ([0.0, 1.0], {"start": 0, "end": 2}, AudioShapeError),
        (np.ones(2, dtype=np.int16), {"start": 0, "end": 2}, AudioShapeError),
        (np.array([0.0, np.nan]), {"start": 0, "end": 2}, AudioShapeError),
        (np.array([0.0, np.inf]), {"start": 0, "end": 2}, AudioShapeError),
        (np.ones(2, dtype=np.float32), {"start": 0, "end": 2, "axis": 2}, AudioShapeError),
        (np.ones(2, dtype=np.float32), {"start": -1, "end": 2}, InvalidParameterError),
        (np.ones(2, dtype=np.float32), {"start": 1, "end": 1}, InvalidParameterError),
        (np.ones(2, dtype=np.float32), {"start": 0, "end": 3}, InvalidParameterError),
        (np.ones(2, dtype=np.float32), {"start": 0.5, "end": 2}, InvalidParameterError),
        (np.ones(2, dtype=np.float32), {"start": 0, "end": 2.0}, InvalidParameterError),
        (
            np.ones(2, dtype=np.float32),
            {"start": 0, "end": 2, "anchor": 1.5},
            InvalidParameterError,
        ),
        (
            np.ones(2, dtype=np.float32),
            {"start": 0, "end": 2, "window_length": 0},
            InvalidParameterError,
        ),
        (
            np.ones(2, dtype=np.float32),
            {"start": 0, "end": 2, "window_length": -1},
            InvalidParameterError,
        ),
    ],
)
def test_invalid_inputs_raise_typed_exceptions(
    audio: object, kwargs: dict[str, object], exception: type[AudioSignalError]
) -> None:
    with pytest.raises(exception):
        find_smooth_cut_point(audio, **kwargs)  # type: ignore[arg-type]


def test_empty_audio_rejects_non_empty_range() -> None:
    with pytest.raises(InvalidParameterError):
        find_smooth_cut_point(np.empty(0, dtype=np.float32), start=0, end=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_terminal_padding_finds_maximal_exact_zero_suffix(dtype: type[np.floating]) -> None:
    audio = np.array([0.5, -0.0, 0.0, 0.0], dtype=dtype)

    analysis = analyze_terminal_padding(audio)

    assert analysis.sample_count == 4
    assert analysis.suffix_start_sample == 1
    assert analysis.suffix_samples == 3
    assert not analysis.all_zero
    assert not analysis.is_empty


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_terminal_padding_keeps_subnormal_values_as_signal(dtype: type[np.floating]) -> None:
    zero = np.array(0.0, dtype=dtype)
    one = np.array(1.0, dtype=dtype)
    subnormal = np.nextafter(zero, one)
    audio = np.array([0.5, subnormal, 0.0, -0.0], dtype=dtype)

    analysis = analyze_terminal_padding(audio)

    assert analysis.suffix_start_sample == 2
    assert analysis.suffix_samples == 2


def test_terminal_padding_distinguishes_all_zero_and_empty_inputs() -> None:
    all_zero = analyze_terminal_padding(np.zeros(5, dtype=np.float64))
    empty = analyze_terminal_padding(np.empty(0, dtype=np.float64))
    empty_lanes = analyze_terminal_padding(np.empty((0, 5), dtype=np.float64))

    assert all_zero.all_zero and not all_zero.is_empty
    assert all_zero.suffix_start_sample == 0
    assert all_zero.suffix_samples == 5
    assert not empty.all_zero and empty.is_empty
    assert empty.suffix_start_sample == 0 and empty.suffix_samples == 0
    assert not empty_lanes.all_zero and empty_lanes.is_empty
    assert empty_lanes.suffix_start_sample == 5 and empty_lanes.suffix_samples == 0


def test_terminal_padding_requires_zero_samples_in_every_lane() -> None:
    audio = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])

    analysis = analyze_terminal_padding(audio)

    assert analysis.suffix_start_sample == 2
    assert analysis.suffix_samples == 2


def test_terminal_padding_supports_nonfinal_sample_axes() -> None:
    samples_first = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    analysis = analyze_terminal_padding(samples_first, axis=0)

    assert analysis.sample_count == 4
    assert analysis.suffix_start_sample == 2
    assert analysis.suffix_samples == 2


@pytest.mark.parametrize("axis", [-4, 3])
def test_terminal_padding_rejects_invalid_axes(axis: int) -> None:
    with pytest.raises(AudioShapeError):
        analyze_terminal_padding(np.zeros((2, 3, 4), dtype=np.float32), axis=axis)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_terminal_padding_rejects_nonfinite_values(value: float) -> None:
    audio = np.array([0.0, value], dtype=np.float64)

    with pytest.raises(AudioShapeError, match="finite"):
        analyze_terminal_padding(audio)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_terminal_padding_randomized_noncontiguous_arrays(
    dtype: type[np.floating], axis: int
) -> None:
    rng = np.random.default_rng(20261219)
    choices = np.array([0.0, 0.0, -1.0, 1.0, 1.0e-20], dtype=dtype)
    audio = rng.choice(choices, size=(8, 7, 9))[::2, ::2, ::2].transpose(2, 0, 1)
    moved = np.moveaxis(audio, axis, -1)
    active_samples = np.any(moved != 0, axis=tuple(range(moved.ndim - 1)))
    nonzero_samples = np.flatnonzero(active_samples)
    expected_start = int(nonzero_samples[-1] + 1) if nonzero_samples.size else 0

    analysis = analyze_terminal_padding(audio, axis=axis)

    assert analysis.suffix_start_sample == expected_start
    assert analysis.suffix_samples == audio.shape[axis] - expected_start
    assert analysis.all_zero is (nonzero_samples.size == 0)
    assert not analysis.is_empty


def test_terminal_padding_does_not_classify_quiet_nonzero_tail_as_padding() -> None:
    audio = np.array([1.0, 1.0e-30, 1.0e-30, 0.0], dtype=np.float64)

    analysis = analyze_terminal_padding(audio)

    assert analysis.suffix_start_sample == 3
    assert analysis.suffix_samples == 1


def test_audio_chunks_are_bounded_for_noncontiguous_arrays() -> None:
    source = np.arange(_ARRAY_CHUNK_SIZE * 3, dtype=np.float64).reshape(3, -1)[:, ::2]

    largest_chunk = max(chunk.size for chunk in _iter_array_chunks(source))

    assert largest_chunk <= _ARRAY_CHUNK_SIZE



def test_terminal_padding_result_is_immutable() -> None:
    analysis = analyze_terminal_padding(np.zeros(3, dtype=np.float64))

    attribute = "suffix_start_sample"
    with pytest.raises(AttributeError):
        setattr(analysis, attribute, 1)


def test_terminal_padding_preserves_input_validation_contract() -> None:
    invalid_inputs = [
        [0.0, 1.0],
        np.ones(2, dtype=np.int16),
        np.array(1.0, dtype=np.float64),
    ]

    for audio in invalid_inputs:
        with pytest.raises(AudioShapeError):
            analyze_terminal_padding(audio)  # type: ignore[arg-type]

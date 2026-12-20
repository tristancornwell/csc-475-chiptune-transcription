import argparse
from typing import Any
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

TEMPO_AC_SIZE = 8



def get_change_points(values, sr, hop_length=512) -> list[tuple[float, Any]]:
    """Convert frame-wise values into (time, value) change points."""
    values = list(values)
    if not values:
        return []

    change_points = [(0.0, values[0])]
    for frame, value in enumerate(values[1:], start=1):
        if value != values[frame - 1]:
            time = float(librosa.frames_to_time(frame, sr=sr, hop_length=hop_length))
            change_points.append((time, value))
    return change_points


def plot_tempogram(tempogram, frequencies, sr, hop_length, title, filename):
    valid_rows = np.flatnonzero(np.isfinite(frequencies) & (frequencies > 0))
    row_order = valid_rows[np.argsort(frequencies[valid_rows])]
    figure, axis = plt.subplots(figsize=(12, 6))
    image = librosa.display.specshow(
        np.abs(tempogram[row_order]),
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="tempo",
        y_coords=frequencies[row_order],
        ax=axis,
    )
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="Magnitude")
    figure.tight_layout()
    figure.savefig(filename, dpi=150)
    plt.close(figure)


def get_tempo(
    y,
    sr,
    onset_envelope=None,
    tempogram=None,
    hop_length=512,
):
    """
    Get the tempo of an audio file.

    Parameters:
        y (np.ndarray[float]): Audio time series.
        sr (int): Sampling rate of `y`.
        onset_envelope (np.ndarray[float]): (Optional) Pre-computed onset envelope of the audio signal.

    Returns:
        out (np.ndarray[float]): Frame-wise tempos in beats per minute (BPM).
            Estimates that last less than TEMPO_AC_SIZE are treated as
            short-lived fluctuations and replaced by the global estimate.
        If return_unstabilized is True, also returns the original frame-wise
        estimates before stabilization.
    """
    if onset_envelope is None:
        onset_envelope = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    tempo = librosa.feature.tempo(
        y=y,
        sr=sr,
        onset_envelope=onset_envelope,
        tg=tempogram,
        hop_length=hop_length,
        aggregate=None,
    )
    # print(f"Initial tempo estimate: {[(round(time, 2), tempo) for time, tempo in get_change_points([round(float(x), 2) for x in tempo], sr, hop_length)]}")

    min_change_frames = max(
        1,
        int(librosa.time_to_frames(TEMPO_AC_SIZE, sr=sr, hop_length=hop_length)),
    )

    stabilized_tempo = tempo.copy()
    rounded_tempo = np.round(tempo, 2)
    start = 0
    while start < len(tempo):
        end = start + 1
        while end < len(tempo) and rounded_tempo[end] == rounded_tempo[start]:
            end += 1
        if end - start < min_change_frames:
            if start > 0 and end == len(tempo) or (end < len(tempo) - 1 and rounded_tempo[start - 1] == rounded_tempo[end + 1]):
                stabilized_tempo[start:end] = stabilized_tempo[start - 1]
        start = end
    
        stabilized_tempo_changes = get_change_points(
        [round(float(value), 2) for value in stabilized_tempo],
        sr=sr,
        hop_length=hop_length,
    )
        
    return stabilized_tempo, tempo, stabilized_tempo_changes


def get_time_signature(
    y,
    sr,
    onset_envelope=None,
    hop_length=512,
    hybrid_tempogram=None,
    frequencies=None,
):
    """
    Estimate the local time signature for each onset-envelope frame.

    The returned array has shape (n_frames, 2), with each row containing
    (beats_per_measure, denominator). The metrogram compares the default
    meter factors plus 1/15 and 2/15, with 2/15 mapped to 15/8. Scores are
    smoothed over METER_SMOOTHING_BEATS estimated beats to suppress
    short-lived meter changes. If return_metrogram is True, also return
    the unsmoothed and smoothed metrograms, and the Fourier tempogram.
    """
    if onset_envelope is None:
        onset_envelope = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    hybrid_win_length = int(
        librosa.time_to_frames(TEMPO_AC_SIZE, sr=sr, hop_length=hop_length)
    )
    if hybrid_tempogram is None:
        hybrid_tempogram = librosa.feature.hybrid_tempogram(
            y=y,
            sr=sr,
            onset_envelope=onset_envelope,
            hop_length=hop_length,
            win_length=hybrid_win_length,
        )
    if frequencies is None:
        frequencies = librosa.fourier_tempo_frequencies(
            sr=sr,
            hop_length=hop_length,
            win_length=hybrid_win_length,
        )
    factors = np.array([1 / 3, 1 / 4, 1 / 5, 1 / 7, 1 / 15, 2 / 15])
    metrogram = librosa.feature.metrogram(
        tg=hybrid_tempogram,
        freqs=frequencies,
        factors=factors,
        aggregate=np.sum,
    )

    signatures = np.array([[3, 4], [4, 4], [5, 4], [7, 4], [15, 4], [15, 8]])
    time_signatures = signatures[np.argmax(metrogram, axis=0)]
    
    meter_changes = get_change_points(
        [(int(beats), int(denominator)) for beats, denominator in time_signatures],
        sr=sr,
        hop_length=hop_length,
    )

    if len(meter_changes) > 1:
        # ignore pickup measures at the beginning of the piece
        if meter_changes[1][0] < 1.0:
            meter_changes.pop(0)

        meter_changes[0] = (0.0, meter_changes[0][1])

        # remove meter changes that quickly revert back to the previous meter
        filtered_meter_changes = [meter_changes[0]]
        skipped = False
        for i in range(1, len(meter_changes)):
            if skipped:
                skipped = False
                continue

            time, meter = meter_changes[i]
            prev_time, prev_meter = filtered_meter_changes[-1]

            if i + 1 < len(meter_changes):
                next_time, next_meter = meter_changes[i + 1]
                if next_meter == prev_meter and (next_time - time) < 2.0:
                    skipped = True
                    continue

            if i + 1 == len(meter_changes):
                next_time = librosa.frames_to_time(
                    len(time_signatures),
                    sr=sr,
                    hop_length=hop_length
                )

            if next_time - time < 0.5:
                continue

            filtered_meter_changes.append((time, meter))
    else:
        filtered_meter_changes = meter_changes

    return time_signatures, metrogram, filtered_meter_changes


def get_tempo_and_meter_changes(y, sr, hop_length=512):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempo, unstabilized_tempo, tempo_changes = get_tempo(
        y,
        sr,
        onset_env,
        hop_length=hop_length,
    )
    time_signatures, metrogram, meter_changes = get_time_signature(
        y,
        sr,
        onset_env,
        hop_length=hop_length,
    )
    return tempo_changes, meter_changes


def main():
    argparser = argparse.ArgumentParser(description="Analyze tempo and meter changes in an audio file.")
    argparser.add_argument("audio_file", help="Path to the audio file to analyze", default="kirby")

    args = argparser.parse_args()

    if args.audio_file == "kirby":
        SOUND_WAV = "data/191_Kirby_sAdventure_41_42KirbysDreamLandTitleScreen.wav"
    elif args.audio_file == "ducktales":
        SOUND_WAV = "data/093_DuckTales_06_07TheMoon.wav"
    elif args.audio_file == "yoshi":
        SOUND_WAV = "data/394_Yoshi_sCookie_07_081PMusicTypeD.wav"
    elif args.audio_file == "mario":
        SOUND_WAV = "data/Super_Mario_Bros_(NES)_Music_-_Underwater_Theme (trimmed by happyscribe.com).wav"
    else:
        SOUND_WAV = str(args.audio_file)

    sound_path = Path(SOUND_WAV)

    if not sound_path.name.endswith(".wav"):
        print(f"Error: The specified audio file '{SOUND_WAV}' is not a WAV file.")
        return

    if not sound_path.exists():
        print(f"Error: The specified audio file '{SOUND_WAV}' does not exist.")
        return

    y, sr = librosa.load(SOUND_WAV, sr=None)
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    win_length = int(librosa.time_to_frames(TEMPO_AC_SIZE, sr=sr, hop_length=hop_length))
    
    tempogram = librosa.feature.tempogram(
        y=y,
        sr=sr,
        onset_envelope=onset_env,
        hop_length=hop_length,
        win_length=win_length,
    )
    hybrid_tempogram = librosa.feature.hybrid_tempogram(
        y=y,
        sr=sr,
        onset_envelope=onset_env,
        hop_length=hop_length,
        win_length=win_length,
    )
    frequencies = librosa.fourier_tempo_frequencies(
        sr=sr,
        hop_length=hop_length,
        win_length=win_length,
    )
    tempo, unstabilized_tempo, tempo_changes = get_tempo(
        y,
        sr,
        onset_env,
        tempogram=tempogram,
        hop_length=hop_length,
    )
    # beat_tempo = librosa.feature.tempo(sr=sr, tg=tempogram, hop_length=hop_length)
    # beat_frames = get_beats(
    #     y,
    #     sr,
    #     onset_env,
    #     bpm=beat_tempo,
    #     hop_length=hop_length,
    # )
    time_signatures, metrogram, meter_changes = get_time_signature(
        y,
        sr,
        onset_env,
        hop_length=hop_length,
        hybrid_tempogram=hybrid_tempogram,
        frequencies=frequencies
    )

    print(f"Tempo changes (time, BPM): {[(round(time, 2), tempo) for time, tempo in tempo_changes]}")
    print(f"Meter changes (time, meter): {[(round(time, 2), f'{numerator}/{denominator}') for time, (numerator, denominator) in meter_changes]}")

    tempo_times = librosa.frames_to_time(
        np.arange(unstabilized_tempo.size),
        sr=sr,
        hop_length=hop_length,
    )
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(tempo_times, unstabilized_tempo)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Tempo (BPM)")
    axis.set_title("Unstabilized Tempo Estimate")
    figure.tight_layout()
    figure.savefig("unstabilized_tempo.png", dpi=150)
    plt.close(figure)

    autocorrelation_frequencies = librosa.tempo_frequencies(
        n_bins=tempogram.shape[-2],
        sr=sr,
        hop_length=hop_length,
    )
    plot_tempogram(
        tempogram,
        autocorrelation_frequencies,
        sr,
        hop_length,
        "Autocorrelation Tempogram",
        "tempogram.png",
    )
    plot_tempogram(
        hybrid_tempogram,
        frequencies,
        sr,
        hop_length,
        "Hybrid Tempogram",
        "hybrid_tempogram.png",
    )

    times = librosa.frames_to_time(
        np.arange(metrogram.shape[-1]),
        sr=sr,
        hop_length=hop_length,
    )
    meter_labels = ["3/4", "4/4", "5/4", "7/4", "15/4", "15/8"]

    plt.figure(figsize=(12, 6))
    for scores, label in zip(metrogram, meter_labels):
        plt.plot(times, scores, label=label)
    plt.xlabel("Time (s)")
    plt.ylabel("Meter score")
    plt.title("Metrogram")
    plt.legend(title="Time signature")
    plt.tight_layout()
    plt.savefig("metrogram.png", dpi=150)

if __name__ == "__main__":
    main()
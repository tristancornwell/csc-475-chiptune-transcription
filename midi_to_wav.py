# renders midis in generated_midis/ whose names match a regex.
# each becomes its own wav in generated_wavs/
# if no regex given, renders all .mid files
#
# usage: python midi_to_wav.py [regex]
#   e.g. python midi_to_wav.py "^duck.*\.mid$"

import argparse
import os
import re
import sys
import numpy as np
from mido import MidiFile, tick2second
from scipy.io.wavfile import write

MIDI_DIR = "generated_midis"
WAV_DIR = "generated_wavs"

sr = 44100
amp = 1.0
num_sinusoids = 50


# assume A4 = 440Hz
def midi2freq(midi_note):
    return 440 * 2 ** ((midi_note - 69) / 12)


# Triangle wave generator
def create_triangle(note, duration, num_sinusoids, amp, sample_rate):
    t = np.arange(0, duration, 1.0 / sample_rate)
    freq = midi2freq(note)
    output = np.zeros_like(t)
    for n in range(1, 2 * num_sinusoids, 2):
        sign = (-1) ** ((n - 1) / 2)
        output += (8 / (np.pi ** 2)) * sign * (1.0 / (n ** 2)) * np.sin(2 * np.pi * n * freq * t)
    return amp * output

# ADSR envelopse
def generate_adsr_envelope(dur, attack_pct, decay_pct, sustain_level, release_pct, srate=sr):
    adr_sum = attack_pct + decay_pct + release_pct
    if adr_sum > 1.0:
        raise ValueError(
            f"The sum of Attack, Decay, and Release percentages ({adr_sum * 100:.1f}%) "
            f"cannot exceed 100%."
        )
    total_samples = int(dur * srate)
    a_samples = int(attack_pct * total_samples)
    d_samples = int(decay_pct * total_samples)
    r_samples = int(release_pct * total_samples)
    s_samples = total_samples - (a_samples + d_samples + r_samples)

    attack_stage = np.linspace(0.0, 1.0, a_samples, endpoint=False)
    decay_stage = np.linspace(1.0, sustain_level, d_samples, endpoint=False)
    sustain_stage = np.full(s_samples, sustain_level)
    release_stage = np.linspace(sustain_level, 0.0, r_samples, endpoint=True)
    return np.concatenate([attack_stage, decay_stage, sustain_stage, release_stage])

# returns one list per track of (midi_note, start_time_sec, duration_sec)
# rests are not needed since silence is implicit when rendering
def midi_note_parser(midi_file):
    all_notes = []
    ticks_per_beat = midi_file.ticks_per_beat

    # Tempo is global in MIDI; use the first track carrying tempo events.
    tempo_track = next(
        (track for track in midi_file.tracks if any(msg.type == 'set_tempo' for msg in track)),
        None,
    )
    tempo_changes = [(0, 500000)]
    if tempo_track is not None:
        tick = 0
        for msg in tempo_track:
            tick += msg.time
            if msg.type == 'set_tempo':
                tempo_changes.append((tick, msg.tempo))
    tempo_changes.sort(key=lambda change: change[0])

    def tick_to_seconds(target_tick):
        seconds = 0.0
        previous_tick = 0
        tempo = 500000
        for change_tick, new_tempo in tempo_changes:
            if change_tick > target_tick:
                break
            seconds += tick2second(change_tick - previous_tick, ticks_per_beat, tempo)
            previous_tick = change_tick
            tempo = new_tempo
        return seconds + tick2second(target_tick - previous_tick, ticks_per_beat, tempo)

    for track in midi_file.tracks:
        active_notes = {}
        current_tick = 0
        track_notes = []
        for msg in track:
            current_tick += msg.time
            note_key = (msg.channel, msg.note) if msg.type in ('note_on', 'note_off') else None
            if msg.type == 'note_on' and msg.velocity > 0:
                active_notes.setdefault(note_key, []).append(tick_to_seconds(current_tick))
            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                if note_key in active_notes:
                    start_time = active_notes[note_key].pop(0)
                    track_notes.append((
                        msg.note,
                        start_time,
                        tick_to_seconds(current_tick) - start_time,
                    ))
                    if not active_notes[note_key]:
                        del active_notes[note_key]
        if track_notes:
            all_notes.append(track_notes)
    return all_notes


def render_score(score, total_length):
    total_samples = int(total_length * sr)
    master_track = np.zeros(total_samples)
    track_gain = 0.7 / max(len(score), 1)
    for track in score:
        for (midi_note, start_time, note_dur) in track:
            envelope = generate_adsr_envelope(note_dur, 0.25, 0.15, 0.7, 0.35, sr)
            wave = create_triangle(midi_note, note_dur, num_sinusoids, amp, sr)
            # truncate in case rounding makes wave/envelope lengths differ
            min_length = min(len(envelope), len(wave))
            note_audio = envelope[:min_length] * wave[:min_length] * track_gain
            start_index = int(np.round(start_time * sr))
            end_index = min(start_index + min_length, total_samples)
            if end_index <= start_index:
                continue
            master_track[start_index:end_index] += note_audio[:end_index - start_index]
    return np.clip(master_track, -1.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render matching midis in generated_midis/ to wavs in generated_wavs/")
    parser.add_argument("pattern", nargs="?", default=r"\.mid$",
                        help="regex matched (re.search) against midi filenames (default: all .mid files)")
    args = parser.parse_args()

    # check for valid regex
    try:
        regex = re.compile(args.pattern)
    except re.error as e:
        print(f"Invalid regex: {e}")
        return 1

    # check exisstence of midi dir
    if not os.path.isdir(MIDI_DIR):
        print(f"Directory '{MIDI_DIR}/' not found")
        return 1

    # regex search returns at least one .mid file in midi dir
    midi_files = sorted(f for f in os.listdir(MIDI_DIR)
                        if f.lower().endswith(".mid") and regex.search(f))
    if not midi_files:
        print(f"No .mid files in '{MIDI_DIR}/' match '{args.pattern}'")
        return 0

    # make dir for wav files if needed
    os.makedirs(WAV_DIR, exist_ok=True)

    # generate wav file for each midi file
    for filename in midi_files:
        mid = MidiFile(os.path.join(MIDI_DIR, filename), clip=True)
        score = midi_note_parser(mid)
        # skip midis with no notes
        if not score or mid.length <= 0:
            print(f"Skipping '{filename}': no notes found")
            continue
        audio = render_score(score, mid.length)
        out_name = os.path.splitext(filename)[0] + ".wav"
        audio_int16 = (audio * 32767).astype(np.int16)
        write(os.path.join(WAV_DIR, out_name), sr, audio_int16)
        print(f"Saved '{WAV_DIR}/{out_name}'")
    return 0


if __name__ == '__main__':
    sys.exit(main())

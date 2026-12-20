# takes any number of monophonic wav files and outputs a midi file with the
# corresponding tracks
# usage: python wav_to_midi.py [input any number of monophonic wav tracks] [output filename you want]
# e.g.,
# python wav_to_midi.py data/Separated\ Tracks/DuckTales/093_DuckTales_06_07TheMoon_Track1.wav data/Separated\ Tracks/DuckTales/093_DuckTales_06_07TheMoon_Track2.wav duck-tales-1and2.mid

from dataclasses import dataclass
import enum
import sys
import os
import numpy as np
import librosa
import mido
from mido import Message, MidiFile, MidiTrack
from typing import Any

from Rafael.tempo_beat import get_tempo_and_meter_changes

FRAME_LENGTH = 1024
HOP_LENGTH = 128

# chiptune pitch_detection functions for the different NESMDB tracks
# tracks are constrained to midi notes in [21, 108]
# pulse generators can only go as low as note 32, triangle can go to 21
# going to 32 allows for more fine-grain pitch detection, but can lose lower notes
def pitch_detection(x, srate, fmin=librosa.midi_to_hz(32), fmax=librosa.midi_to_hz(108), output_midi=False):
    f0s, voiced_flags, voiced_probs = librosa.pyin(
        x, sr=srate, fmin=fmin, fmax=fmax,
        frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    # timestamps for sonification
    times = librosa.times_like(f0s, sr=srate, hop_length=HOP_LENGTH)
    f0s = np.nan_to_num(f0s)
    if output_midi:
        f0s[f0s != 0] = np.rint(librosa.hz_to_midi(f0s[f0s != 0]))
    return f0s, times

def segment_notes(pitches, onsets, min_frames=5, retrigger_guard=10):
    # get indexes of pitch changes
    edges = np.flatnonzero(np.diff(pitches)) + 1
    # pad start and end to avoid clipping
    edges = np.concatenate(([0], edges, [len(pitches)]))

    notes = []
    # loop over all segments where pitch doesn't change
    for start, end in zip(edges[:-1], edges[1:]):
        # skip rests and very short notes (assume to be glitches/noise)
        if pitches[start] == 0 or end - start < min_frames:
            continue
        cuts = [start]
        # add cuts to segment if onset within [start + retrigger_guard, end - retrigger_guard)
        for onset in onsets:
            # use retrigger_guard to avoid onsets very close to start/end bound
            if onset - cuts[-1] >= retrigger_guard and end - onset >= retrigger_guard:
                cuts.append(onset)
        cuts.append(end)
        # add all notes within the same pitch segment
        notes += [(int(start_frame), int(end_frame), int(pitches[start])) for start_frame, end_frame in zip(cuts[:-1], cuts[1:])]
    return notes

@dataclass
class Event:
    time: float

@dataclass
class TempoEvent(Event):
    tempo: int

@dataclass
class MeterEvent(Event):
    meter: tuple[int, int]

@dataclass
class NoteOnEvent(Event):
    pitch: int

@dataclass
class NoteOffEvent(Event):
    pitch: int

def pitches_to_midi_track(sr, midi_pitches, times, onsets, mid, tempo_changes = [(0, 120)], meter_changes = [(0, (4, 4))]) -> MidiTrack:
    track = MidiTrack()
    converted_tempo_changes = [(time, mido.bpm2tempo(bpm)) for time, bpm in tempo_changes]
    first_tempo = converted_tempo_changes[1]
    segmented_pitches = segment_notes(midi_pitches, onsets)
    tempo_changes_frames = [TempoEvent(time, tempo) for time, tempo in converted_tempo_changes]
    pitch_events = [NoteOnEvent(librosa.frames_to_time(start, sr=sr, hop_length=HOP_LENGTH), pitch) for start, end, pitch in segmented_pitches] + [NoteOffEvent(librosa.frames_to_time(end, sr=sr, hop_length=HOP_LENGTH), pitch) for start, end, pitch in segmented_pitches]
    meter_changes_frames = [MeterEvent(time, meter) for time, meter in meter_changes]
    events = sorted(tempo_changes_frames + pitch_events + meter_changes_frames, key=lambda e: e.time)

    # default tempo is 500000 = 120 BPM
    track.append(mido.MetaMessage('set_tempo', tempo=first_tempo, time=0))

    # add new notes on pitch changes, and split sequential same-pitch notes using onsets
    for event in events:
        if isinstance(event, NoteOnEvent):
            on = int(librosa.time_to_frames(event.time, sr=sr, hop_length=HOP_LENGTH))
            track.append(Message('note_on', note=event.pitch, velocity=10, time=on - last_frame))
            track.append(Message('note_off', note=event.pitch, velocity=0, time=duration))
            last_frame = event.time
    return track

def main() -> int:
    # error check early so no wait
    if not sys.argv[-1].endswith(".mid"):
        print("Please provide an output filename ending in .mid after the input filenames")
        return 0
    for input_file in sys.argv[1:-1]:
        if not input_file.endswith(".wav"):
            print("Please input only .wav files")
            return 0

    # get tempo and meter, assume last file is the non-separated track for tempo/meter detection
    (wav_input, srate) = librosa.load(sys.argv[-1])
    tempo_changes, meter_changes = get_tempo_and_meter_changes(wav_input, srate, hop_length=512)

    # do actual work here
    midi_output = MidiFile()
    for input_file in sys.argv[1:-2]:
        # load file
        (wav_input,srate) = librosa.load(input_file)
        # get midi pitches and timing
        midi_pitches, pitch_times = pitch_detection(wav_input, srate, output_midi=True)
        # get onsets
        est_onsets = librosa.onset.onset_detect(y=wav_input, sr=srate, units='frames', hop_length=HOP_LENGTH)
        # use onsets and pitches to create track and append it
        new_track = pitches_to_midi_track(srate, midi_pitches, pitch_times, est_onsets, midi_output, tempo_changes, meter_changes)
        midi_output.tracks.append(new_track)
        
    # output new midi file
    os.makedirs(os.path.dirname("generated_midis/"), exist_ok=True) # make new dir if needed
    midi_output.save(filename=f"generated_midis/{sys.argv[-1]}")
    print(f"MIDI file saved successfully as '{sys.argv[-1]}'")
    return 0
    
if __name__ == '__main__':
    sys.exit(main())

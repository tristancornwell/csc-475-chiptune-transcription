# takes any number of monophonic wav files and outputs a midi file with the
# corresponding tracks
# usage: python wav_to_midi.py [input any number of monophonic wav tracks] [output filename you want]
# e.g.,
# python wav_to_midi.py data/Separated\ Tracks/DuckTales/093_DuckTales_06_07TheMoon_Track1.wav data/Separated\ Tracks/DuckTales/093_DuckTales_06_07TheMoon_Track2.wav duck-tales-1and2.mid

import sys
import os
import numpy as np
import librosa
import mido
from mido import Message, MidiFile, MidiTrack
from scipy.signal import medfilt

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

def pitches_to_midi_track(midi_pitches, times, onsets, mid, tempo=500000,
                          min_gap=0.05, min_frames=2) -> MidiTrack:
    track = MidiTrack()
    # default tempo is 500000 = 120 BPM
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))

    # manual conversion to ticks
    ticks_per_beat = mid.ticks_per_beat
    bpm = mido.tempo2bpm(tempo)
    def sec_to_ticks(sec):
        beats = sec * (bpm / 60.0)
        return int(round(beats * ticks_per_beat))

    # median filter removes single-frame glitches (octave errors, etc.)
    smoothed = medfilt(midi_pitches, kernel_size=5)

    # times where the smoothed pitch changes
    change_times = times[np.flatnonzero(np.diff(smoothed) != 0) + 1]

    # boundaries = onsets + pitch changes
    # also avoid clipping with [0.0] and [times[-1]] at ends
    candidates = np.unique(np.concatenate(([0.0], onsets, change_times, [times[-1]])))
    boundaries = [candidates[0]]
    # if two sequential entries are within min_gap, discard the second one
    for b in candidates[1:-1]:
        if b - boundaries[-1] >= min_gap:
            boundaries.append(b)
    boundaries.append(candidates[-1])

    last_event_time = 0.0
    for start_time, end_time in zip(boundaries[:-1], boundaries[1:]):
        in_segment = (times >= start_time) & (times < end_time)
        voiced = smoothed[in_segment]
        voiced = voiced[voiced > 0]
        # ignore rests (and really short notes iff min_frames > 1)
        if len(voiced) < min_frames:
            continue
        # assign most common pitch in the segment
        pitch = int(np.bincount(voiced.astype(int)).argmax())
        track.append(Message('note_on', note=pitch, velocity=10,
                             time=sec_to_ticks(start_time - last_event_time)))
        track.append(Message('note_off', note=pitch, velocity=0,
                             time=sec_to_ticks(end_time - start_time)))
        last_event_time = end_time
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
        
    # do actual work here
    midi_output = MidiFile()
    for input_file in sys.argv[1:-1]:
        # load file
        (wav_input,srate) = librosa.load(input_file)
        # get midi pitches and timing
        midi_pitches, pitch_times = pitch_detection(wav_input, srate, output_midi=True)
        # get onsets
        est_onsets = librosa.onset.onset_detect(y=wav_input, sr=srate, units='time', hop_length=HOP_LENGTH)
        # use onsets and pitches to create track and append it
        new_track = pitches_to_midi_track(midi_pitches, pitch_times, est_onsets, midi_output)
        midi_output.tracks.append(new_track)
        
    # output new midi file
    os.makedirs(os.path.dirname("generated_midis/"), exist_ok=True) # make new dir if needed
    midi_output.save(filename=f"generated_midis/{sys.argv[-1]}")
    print(f"MIDI file saved successfully as '{sys.argv[-1]}'")
    return 0
    
if __name__ == '__main__':
    sys.exit(main())

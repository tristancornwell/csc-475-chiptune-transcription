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
from MIDI_to_Sheet import transcribe_MIDI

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

def pitches_to_midi_track(midi_pitches, times, onsets, mid, tempo=500000) -> MidiTrack:
    track = MidiTrack()
    # default tempo is 500000 = 120 BPM
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))

    frame_sec = times[1] - times[0]
    # use frames instead of seconds
    def frame_to_ticks(frame):
        return int(round(mido.second2tick(frame * frame_sec, mid.ticks_per_beat, tempo)))

    last_tick = 0
    # add new notes on pitch changes, and split sequential same-pitch notes using onsets
    for start, end, pitch in segment_notes(midi_pitches, onsets):
        on, off = frame_to_ticks(start), frame_to_ticks(end)
        track.append(Message('note_on', note=pitch, velocity=10, time=on - last_tick))
        track.append(Message('note_off', note=pitch, velocity=0, time=off - on))
        last_tick = off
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
        est_onsets = librosa.onset.onset_detect(y=wav_input, sr=srate, units='frames', hop_length=HOP_LENGTH)
        # use onsets and pitches to create track and append it
        new_track = pitches_to_midi_track(midi_pitches, pitch_times, est_onsets, midi_output)
        midi_output.tracks.append(new_track)
        
    # output new midi file
    os.makedirs(os.path.dirname("generated_midis/"), exist_ok=True) # make new dir if needed
    midi_output.save(filename=f"generated_midis/{sys.argv[-1]}")
    print(f"MIDI file saved successfully as '{sys.argv[-1]}'")
    # render midi file into a score
    os.makedirs(os.path.dirname("generated_scores/"), exist_ok=True) # make new dir if needed
    transcribe_MIDI(filename=f"generated_midis/{sys.argv[-1]}",
                    title=f"{sys.argv[-1][:-4]}",
                    output_filename=f"generated_scores/{sys.argv[-1][:-4]}.xml")
    print(f"XML file saved successfully as '{sys.argv[-1][:-4]}.xml'")

    return 0
    
if __name__ == '__main__':
    sys.exit(main())

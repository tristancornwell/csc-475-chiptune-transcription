#Dec. 7th, 2026
#Ryan N.
#V01016168



import music21 as m21
from music21 import *
from collections import defaultdict
import copy






#Changes the provided MIDI file into a Music21 Score,
#Identifying down to 64th notes
def midi_to_score(midi):
    return m21.converter.parse(midi, quantizePost=True, quarterLengthDivisors=(4, 8, 16, 32))






#Assign names and clefs to each part
def set_clef(score):

    for i, part in enumerate(score.parts, start=1):

        part.partName = f"Part {i}"

        #Collect pitches in the cur part
        pitches = [n.pitch.midi for n in part.recurse().notes if isinstance(n, note.Note)]

        if not pitches:
            continue

        #Calculate avg pitch
        avg_pitch = sum(pitches) / len(pitches)

        #Choose clef based on register
        if avg_pitch < 61:  #Below middle C
            new_clef = clef.BassClef()

        else:
            new_clef = clef.TrebleClef()

        #Remove cur clefs
        for measure in part.getElementsByClass("Measure"):
            for cur_clef in list(measure.getElementsByClass(clef.Clef)):
                measure.remove(cur_clef)

        #Insert new clef at the beginning
        first_measure = part.getElementsByClass("Measure").first()

        if first_measure is not None:
            first_measure.insert(0, new_clef)






#Investigates a given measure of a Music21 score, and checks to see
#Whether the measure contains unnecessary notes in quick succession, that can
#potentially be combined on the sheet music into a more readable form
def analyze_measure(measure, min_dur=0.125):

    #Load events with each note and rest in the given measure
    events = list(measure.recurse().notesAndRests)

    #Load with all notes shorter than the minimum duration provided
    notes = [n for n in events if isinstance(n, (note.Note, chord.Chord)) and float(n.duration.quarterLength) < min_dur]

    #Load with all rests shorter than the minimum duration provided
    rests = [r for r in events if isinstance(r, note.Rest) and float(r.duration.quarterLength) < min_dur]

    #Total number of rests and notes in the measure
    total = len(events)

    #Return the measure number, total notes and rest vs. short notes and short rests, and a ratio of how many notes in the measure are
    #quicker/closer than we'd like them to be.
    return {"measure": measure.number, "total_events": total, "short_notes": len(notes), "short_rests": len(rests), "complexity_ratio":
        ((len(notes) + len(rests)) / total if total else 0)}






#Takes a list of notes, and compares them to a given duration
#That we'd like to stay under for practical playing purposes (per sheet music)
#Not necessarily 'oscillation', but notes in rapid succession
def detect_oscillation(notes, min_duration=0.25):

    #Return no notes in quick succession, if there are less than 4 notes in the measure
    if len(notes) < 4:
        return False

    #Return no notes in quick succession, if the given notes aren't note objects (rests or chords)
    if not all(isinstance(n, note.Note) for n in notes):
        return False

    #Loads durs with a float representation of the duration for each note in notes
    durs = [float(n.duration.quarterLength)for n in notes]

    #Sets is_fast to true if all the given durations are less than or equal to our
    #desired minimum
    is_fast = all(d <= min_duration for d in durs)

    return is_fast






#Takes a measure, and finds the specific portions that contain notes in rapid succession
def find_oscillations(measure, window_size=8, min_size=4):

    #Sets notes to contain each note element within the measure
    notes = list(measure.recurse().getElementsByClass(note.Note))

    #Prepare list of oscillations and set i to 0 for use in a loop
    oscillations = []
    i = 0

    #Loop until we've considered every note, and initialize a found flag to false
    while i < len(notes):
        found = False

        #Loop through a window of 8 notes, down to a frame of 4 notes
        for win in range(min(window_size, len(notes) - i), min_size - 1, -1):

            #Load with a sub-list of notes
            sect = notes[i:i + win]

            #If our detect oscillation function returns true, sets
            #our too fast flag, adds the section to the list of
            #'oscillations' in quick succession, increments the length of notes
            #considered by the window length, and sets our found flag, and breaks the loop
            if detect_oscillation(sect):
                oscillations.append(sect)
                i += win
                found = True
                break

        #If we haven't found a section that's too fast, we proceed on to the next note.
        if not found:
            i += 1

    #We return any oscillations we've found
    return oscillations






#Takes a given list of notes, and returns the dominant pitch among them
def dominant_pitch(notes):

    #Initializes a dict to count amount of each note
    note_durs = defaultdict(float)

    #Loop through each note
    for n in notes:

        #If n is a Note element (not a chord or a rest), adds the
        # duration of the note to the dictionary
        if n.isNote:
            note_durs[n.pitch.midi] += float(n.duration.quarterLength)


    #Returns None of there's no note more dominant than another
    if not note_durs:
        return None

    #Return the most frequently played note in the list
    return max(note_durs, key=note_durs.get)






#Replace a detected oscillation section with a shorter simpler notation
# marking the area as having 'vibrato'
def make_simplified_note(notes, start, end, pitch_midi):

    #Set the combined notes to be of the dominant pitch provided
    combined = note.Note(pitch_midi)

    #Set the duration of the replacement note to cover the span of the 'oscillation'
    combined.duration.quarterLength = end - start

    #Give the note the quality of being marked with having 'vibrato'
    combined.expressions.append(expressions.TextExpression("vibrato"))

    #Return the combined/dominant note coverage
    return combined






#Replace any rapid oscillations in a measure with the dominant note among them
def simplify_measure(measure):

    #Find the rapid note areas of the given measure
    oscillations = find_oscillations(measure)

    #For each set of oscillation notes, find the dominant pitch among them, or proceed if no
    #dominant pitch is found
    for notes in oscillations:
        pitch = dominant_pitch(notes)

        if pitch is None:
            continue

        #Find the beginning and end of the section oscillation
        start = notes[0].getOffsetInHierarchy(measure)
        end = max(n.getOffsetInHierarchy(measure) + float(n.duration.quarterLength) for n in notes)

        #Create the filler note to replace the oscillation found
        filler = make_simplified_note(notes, start, end, pitch)

        #Remove each note from the original oscillation
        for n in notes:
            measure.remove(n, recurse=True)

        #Insert the filler note at the oscillation's start position
        measure.insert(start, filler)

    #Return the measure with any relevant replacements done
    return measure






#The focus here is to clean and consolidate rests in the final .xml file
#max_gap: Maximum gap to absorb, in quarter lengths.
#0.125 = 32nd notes
def clean_midi_rests(score, max_gap=0.125, extend_notes=True):

    #Copy the score, so as to not alter the original data
    cleaned = copy.deepcopy(score)

    #Set to a tiny value to handle potential floating point errors
    epsilon = 1e-7

    #Loop through each part in the cleaned score
    for part in cleaned.parts:

        #Loop through each measure element within the current part
        for measure in part.getElementsByClass(stream.Measure):

            #Process each track separately
            track = list(measure.getElementsByClass(stream.Voice))
            containers = track if track else [measure]

            #Loop through each object in the given track or measure
            for container in containers:

                #Remove all existing rests
                for rest in list(container.getElementsByClass(note.Rest)):
                    container.remove(rest)

                #Collect the note and chord events chronologically
                events = sorted(list(container.getElementsByClass((note.Note, chord.Chord))),key=lambda e: e.offset)

                #Skip if no note/chord events
                if not events:
                    continue

                #Extend the notes across any small gaps
                if extend_notes:

                    #Loops through consecutive pairs of notes
                    for cur, following in zip(events, events[1:]):

                        #Set the end of the current note/chord to span its duration from the starting point (offset)
                        cur_end = (cur.offset + cur.duration.quarterLength)

                        #Sets the space between notes as the offset of the subsequent note, minus the ending point of
                        #the current note
                        space = following.offset - cur_end

                        #Determines if the space between notes is small enough to safely remove
                        #Must be meaningfully greater than zero, and must be smaller than the
                        #minimum space being allowed.
                        if epsilon < space <= max_gap + epsilon:
                            cur.duration.quarterLength += space

                #Fill the space between notes with appropriate rests
                container.makeRests(fillGaps=True,timeRangeFromBarDuration=True,inPlace=True)

    #Return the cleaned score
    return cleaned






#Finds existing time signature, or assigns a best estimate
def set_time_sig(score, default="4/4"):

    score = copy.deepcopy(score)
    existing_ts = list(score.recurse().getElementsByClass(meter.TimeSignature))

    #Use existing time sig if found
    if existing_ts:
        ts_string = existing_ts[0].ratioString

    #Assign estimated time sig if not found
    else:
        ts_string = est_time_sig(score, default=default)

    ts = meter.TimeSignature(ts_string)
    parts = list(score.parts)

    if parts:
        for part in parts:
            measures = list(part.getElementsByClass(stream.Measure))

            if measures:
                #Assign to first measure
                measures[0].timeSignature = copy.deepcopy(ts)

            else:
                #If not measured yet, insert at the beginning
                part.insert(0, copy.deepcopy(ts))

    else:
        #For a Score without 'parts'
        score.insert(0, copy.deepcopy(ts))

    return score, ts_string






#Estimate time sig via note distribution
def est_time_sig(score, default="4/4"):

    #Note onset info
    notes = list(score.recurse().notes)
    if not notes:
        return default
    tot_dur = score.highestTime

    #Prep time signature info
    signatures  = ["2/4", "3/4", "4/4", "5/4", "6/4", "3/8", "6/8", "9/8", "12/8"]
    best_sig = default
    best_score = float("inf")

    #Loop through and compare signature options by how cleanly they resolve into their given measures
    for sig in signatures:

        ts = meter.TimeSignature(sig)
        measure_len = ts.barDuration.quarterLength

        #Remainder / Extra duration beyond the final measure
        remainder = tot_dur % measure_len

        #Prioritize signatures that divide cleanly
        remainder_penalty = min(remainder, measure_len - remainder)

        #Prioritize most common signatures for readability
        preference_penalty = {"4/4": 0.00, "3/4": 0.05, "2/4": 0.10, "6/8": 0.10, "5/4": 0.20, "3/8": 0.20, "6/4": 0.25, "9/8": 0.25, "12/8": 0.30,}.get(sig, 0.5)
        score_val = (remainder_penalty + preference_penalty)

        #Update the best option if the current option is better
        if score_val < best_score:
            best_score = score_val
            best_sig = sig

    return best_sig






#Estimates and applies the best key signature for the given score
def set_key_sig(score):

    #Identifies the most likely key & converts to a signature
    est_key = score.analyze('key')
    key_sig = key.KeySignature(est_key.sharps)

    #Applies the key signature to each part
    for part in score.parts:
        measures = part.getElementsByClass("Measure")

        if measures:
            first_measure = measures[0]

            #Remove current signature
            for cur in list(first_measure.getElementsByClass(key.KeySignature)):
                first_measure.remove(cur)

            #Insert the estimated signature
            first_measure.insert(0, key_sig)

        #Insert at beginning if not yet measured
        else:
            part.insert(0, key_sig)

    #Modify accidentals to match new key
    score.makeAccidentals(inPlace=True)
    return










#Set the filename for the target MIDI file, use mido
#To create a MidiFile object for easy access
#Hand the MidiFile off to become a Music21 score
filename = "yoshis-cookie123-medfilt.mid"
score = midi_to_score(filename)

#Write an .xml of the score file
score.write('musicxml', fp='Yoshi-Original.xml')

#Give the score a title
score.metadata = metadata.Metadata()
score.metadata.title = "Yoshi's Cookie Transcription"
score.metadata.composer = " "

#Set the time signature
score, time_sig = set_time_sig(score)

#Set the key
set_key_sig(score)

#Clean up unnecessary rests
cleaned = clean_midi_rests(score, max_gap=0.125, extend_notes=True)

#Estimate and set clefs
set_clef(cleaned)

#Was initially intended to simplify unnecessarily rapid notes across the song
#Further attempts and investigation have revealed that any forms of this process
#Diminish the accuracy of the note timings, and fundamentally alter the song
#for part in cleaned.parts:
#    for measure in part.getElementsByClass("Measure"):
#        simplify_measure(measure)

#Write an XML of the cleaned file
cleaned.write("musicxml", fp="Yoshi-Cleaned.xml")












# partycore-audio-lab

Breakcore-style audio structure analysis lab for Partycore timelines.

The package analyses audio with librosa, computes windowed rhythmic/timbral
features, groups windows into machine-labelled timeline segments, exports JSON
timelines and annotation CSV templates, and can merge human annotation CSVs back
into timeline JSON.

Install in editable mode from this directory:

```bash
pip install -e .
```

CLI entry point:

```bash
partycore-audio analyse path/to/track.wav
partycore-audio batch path/to/audio-folder
partycore-audio merge-human outputs/track_timeline.json labels.csv
```

# Can the classifier tell a motion from its reverse?

## Implemented

The C++17 engine now trains a 24-unit hidden layer with Adam and numerically stable softmax cross-entropy. Python compares a time average, five ordered windows and two wrist trajectories. Each fold holds out one of five groups. Scaling uses training rows only. Confusion matrices have true classes down the rows and predictions across columns.

## Run from this directory

Use Python 3.11+ with NumPy and g++ on PATH.

```sh
python study.py
```

Run `python study.py recordings` with `recordings/GROUP/LABEL/seq_01.npy`. Each numeric array must contain 30 frames of 126 values ordered as two hands, 21 landmarks each, xyz coordinates. Use stable hand slots. Each class must occur in at least two groups. Group by signer when possible. Session splits measure session transfer only. The provided demo uses no personal recordings.

## Recorded findings

Whole-sequence pooling scored 25%, five ordered windows 78.3%, and wrist trajectories 100%. The first ordered model missed an exploratory 80% target. I then isolated wrist motion on the same examples, so the last score needs independent validation. The generator deliberately encodes direction in wrist displacement. These are generated motion pairs, not signs.

## Tested and unverified

Six finite-difference loss gradients passed per training invocation. The file importer reproduced ordered results from 120 temporary arrays. The original C++ demo passed 19 gradient checks and three reruns after the output lifetime fix.

Inspect [the implementation](study.py) and [the recorded output](study.json). This study is a separate command-line entry point. The original dashboard does not run it.

## Proposed only

Record multiple consenting signers, include NO_SIGN and compare with an LSTM on untouched signers. Assess missing-hand frames and false activations.

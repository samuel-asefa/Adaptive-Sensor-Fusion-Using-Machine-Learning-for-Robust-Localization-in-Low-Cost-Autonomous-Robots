# What was wrong, and the corrected results

The first version of this project (commit `fa2e656`, July 2026) had bugs that made its numbers meaningless. In October 2026 I went through the whole pipeline, fixed them, retrained the network and reran every experiment. This page lists what was broken, how the corrected version works, and which old numbers to throw out.

After the fixes, every filter beats plain wheel counting by a lot. The network did not help, though. It was less accurate than a fixed EKF in all three main tests. [FILTER_STUDY.md](FILTER_STUDY.md) picks up from there and explains why.

## What was broken

| Where | What it did | Why it mattered |
| --- | --- | --- |
| Wheel update | Compared the distance rolled in one step with the robot's absolute position | Pulled every filter toward the wrong place |
| Gyro update | Built its measurement out of the filter's own estimate | It added no real information |
| Sonar | The simulator measured the nearest wall, but the filter predicted the distance to the origin | The main cause of errors of 2 to 4 m |
| True motion | The robot did exactly what it was told during testing, but had random motion in the training data | The commands gave away the answer, and training didn't match testing |
| Camera | A failed reading returned the robot's true position | Leaked the answer |
| Network inputs | Training and testing computed several of the 12 inputs differently, and two of them were simulator settings a robot couldn't know | The network was tested on inputs it had never seen |
| Data split | Neighboring time steps landed in both training and test sets, and normalization used all the data | Test scores looked better than they were |
| Saved model | The best weights were only restored if training stopped early, which it didn't | The saved model wasn't the one reported |
| Adaptive EKF | The code didn't follow the formula in its own description | It wasn't the method it claimed to be |
| Fault settings | A probability of 0 was replaced by the default | You couldn't turn a fault off |
| Fault timing | Faults started one step off from the saved times, and the plots used typed-in windows | Shading didn't match the data |
| Statistics | An unpaired ANOVA on paired data, pooled over different tests, with p-values reported as exactly 0 | The tests weren't valid |
| Recovery time | Counted the first good sample after a fault even if the robot was never lost, and dropped runs that never recovered | Two opposite outcomes looked the same |
| Worst error | An average of each run's worst error could be read as the overall worst case | Misleading |
| Random seeds | Some noise had no seed, and trials shared overlapping ones | Couldn't be reproduced |

## How the corrected version works

The state is `[x, y, heading, speed error, turn error]`. The last two describe how far the motors are from what they were told to do. The filter predicts from the commands, then corrects itself with each sensor once:

| Sensor | What the filter compares | Fixed noise setting (standard deviation) |
| --- | --- | --- |
| Wheels | Distance rolled this step | 5.06 mm |
| Gyro | Turn rate | 0.0159 rad/s |
| Sonar | Distance to the wall straight ahead | 6.96 cm |
| Camera | Position | 4.82 cm per axis |

Those noise settings come from training runs with no faults, and all the filters share them. Everything runs at 20 steps per second. The simulator, the filters and the network inputs use the same sonar geometry (`src/geometry.py`). Sonar gives no reading past 4 m, at more than 40 degrees off the wall, or within 10 cm of a corner. A camera that sees fewer than 10 points gives no position. The room is 6 by 6 m now, because the test paths didn't fit in the old 5 m one.

The four methods are plain wheel and gyro counting, an EKF with fixed noise settings, an EKF that adjusts its settings from its own surprises (`R = R + 0.08 (r r^T - S)`, kept within 0.2 to 20 times the fixed value), and an EKF whose settings are divided by the network's confidence scores. Those scores aren't probabilities, and I never checked them as if they were.

With the unmodeled effects switched off, the filter's own uncertainty matches its real error, which is what a correct filter should do (tested). In the realistic tests it is too confident.

### Motion

The motors never do exactly what they're told. The simulator adds a speed error and a turn error that fade in and out over about a second, with standard deviations of 0.03 m/s and 0.05 rad/s:

```
e       = rho * e_previous + sqrt(1 - rho^2) * sigma * noise      rho = exp(-dt / 1 s)
v, w    = commanded speed and turn rate + e
x, y    = x, y + v * dt * (cos(heading + w * dt / 2), sin(heading + w * dt / 2))
heading = heading + w * dt
```

The filter's prediction uses the same equations without the noise, and `P = F P F^T + G Q G^T` for the uncertainty. The updates run in order (wheels, gyro, sonar, camera) with the Joseph form of the covariance update. The code is in `src/fusion/models.py` and `src/fusion/ekf.py`.

### Sensor noise and faults

|  | Normal | Moderate | Severe |
| --- | --- | --- | --- |
| Wheel noise per step | 5 mm | 10 mm | 20 mm |
| Chance of a wheel slip per step | 2% | 8% | 20% |
| Steps where the gyro drifts | 0% | 10% | 35% |
| Chance of a bad echo | 3% | 12% | 25% |
| Light | 0.80 to 1.00 | 0.50 to 0.85 | 0.10 to 0.55 |
| Camera view blocked | 0 to 10% | 5 to 30% | 15 to 75% |

A slip hides 5 to 30% of the distance from the encoder. When the gyro drifts, its zero takes a random step of about 0.005 rad/s every time. A bad echo is off by 10 to 60 cm. Camera noise goes from 2 cm with a full view up to about 19 cm just before it goes blind.

### What the network reads

`src/ml/features.py` computes all 12 inputs, for training and for testing. They only use what the robot could know:

1. Wheel distance compared with the command
2. Gyro turn rate compared with the command
3. Sonar distance compared with the predicted distance
4. Camera x compared with the predicted x
5. Camera y compared with the predicted y
6. Whether the camera has a position
7. Commanded speed
8. The filter's own position uncertainty
9. Share of camera points in view
10. Whether the sonar has a usable echo
11. Average squared wheel mismatch over the last second
12. Average squared gyro mismatch over the last second

Each one is scaled with the mean and spread of the training drives and clipped to 5 standard deviations.

### Training

I generated 400 separate drives of 250 steps, 100,000 readings in total, and split them by drive: 280 for training, 60 for validation and 60 for testing. So 70,000 readings were used for training, not 100,000. The network ran the full 30 epochs and the last one was best, so it may not have finished learning.

| Sensor | Network error (MSE) | Always guessing the average | Rank correlation |
| --- | --- | --- | --- |
| Wheels | 0.0021 | 0.0352 | 0.94 |
| Gyro | 0.0649 | 0.0819 | 0.45 |
| Sonar | 0.0296 | 0.1394 | 0.78 |
| Camera | 0.0067 | 0.0726 | 0.95 |

### Testing

The three main tests have 500 runs each and the targeted ones have 100. All methods see the same readings in a run. Training, validation and test seeds never overlap, and I fixed the settings in `src/simulation/protocol.py` before the full run. No run diverged.

| Used for | Seeds |
| --- | --- |
| Training, validation and test drives | 1,000,000 to 1,000,279, 2,000,000 to 2,000,059 and 3,000,000 to 3,000,059 |
| Network initialization and shuffling | 20261031 |
| Normal, moderate and severe tests | 500 each from 10,000,000, 11,000,000 and 12,000,000 |
| Wheel slip, gyro drift and camera failure tests | 100 each from 20,000,000, 21,000,000 and 22,000,000 |
| New path and fault | 100 from 30,000,000 |
| Speed test | 22 from 40,000,000 |
| Single runs shown in the figures | 42, and 123 for the normal one |

## Corrected results

Average position error in centimeters, with 95% confidence intervals:

| Test | Runs | Wheels and gyro | Fixed EKF | Adaptive EKF | Network |
| --- | --- | --- | --- | --- | --- |
| Normal | 500 | 14.62 [14.00, 15.23] | **1.70 [1.68, 1.73]** | 1.83 [1.78, 1.88] | 1.81 [1.77, 1.85] |
| Moderate | 500 | 28.67 [27.58, 29.75] | **3.89 [3.79, 3.98]** | 5.33 [5.06, 5.60] | 5.08 [4.85, 5.30] |
| Severe | 500 | 46.85 [45.14, 48.57] | **10.30 [9.82, 10.78]** | 13.35 [12.56, 14.15] | 15.52 [14.52, 16.52] |
| Wheel slip | 100 | 18.14 [16.77, 19.51] | **1.79 [1.72, 1.87]** | 1.96 [1.81, 2.11] | 1.95 [1.85, 2.06] |
| Gyro drift | 100 | 23.47 [21.19, 25.75] | **4.77 [3.90, 5.64]** | 9.99 [8.36, 11.63] | 6.69 [5.28, 8.11] |
| Camera failure | 100 | 13.77 [12.51, 15.04] | 2.82 [2.62, 3.02] | 2.79 [2.56, 3.02] | **2.69 [2.48, 2.90]** |
| New path and fault | 100 | 26.07 [23.81, 28.33] | **5.28 [4.85, 5.71]** | 8.78 [7.61, 9.94] | 8.09 [6.98, 9.20] |

How the network compares, run by run. Positive means the network was worse:

| Test | Network vs fixed EKF, cm | d_z | p (t-test / Wilcoxon) | Network vs adaptive EKF, cm | d_z | p (t-test / Wilcoxon) |
| --- | --- | --- | --- | --- | --- | --- |
| Normal | +0.11 [+0.09, +0.12] | 0.56 | 10^-30 / 10^-27 | -0.02 [-0.04, -0.00] | -0.11 | 0.017 / not significant |
| Moderate | +1.19 [+1.05, +1.33] | 0.74 | 10^-48 / 10^-54 | -0.25 [-0.32, -0.18] | -0.32 | 10^-12 / 10^-7 |
| Severe | +5.22 [+4.60, +5.84] | 0.74 | 10^-48 / 10^-57 | +2.17 [+1.86, +2.47] | 0.62 | 10^-37 / 10^-41 |
| Wheel slip | +0.16 [+0.12, +0.20] | 0.78 | 10^-11 / 10^-10 | -0.01 [-0.08, +0.06] | -0.03 | not significant / not significant |
| Gyro drift | +1.92 [+1.25, +2.59] | 0.57 | 10^-7 / 10^-16 | -3.30 [-3.90, -2.70] | -1.09 | 10^-17 / 10^-16 |
| Camera failure | -0.13 [-0.21, -0.05] | -0.34 | 0.003 / 0.004 | -0.10 [-0.18, -0.02] | -0.25 | 0.027 / not significant |
| New path and fault | +2.81 [+2.10, +3.51] | 0.79 | 10^-11 / 10^-15 | -0.69 [-0.90, -0.48] | -0.66 | 10^-9 / 10^-8 |

The p-values are Holm-adjusted within each test. With this many runs, even tiny differences come out significant, so the size of the difference matters more. Not significant doesn't mean equal.

The network only beat the fixed EKF when the camera failed, and only by 0.13 cm. I also tried a fixed EKF that throws out surprising readings (a 99% gate). It averaged 7.02 cm in the moderate test and 23.92 cm in the severe one, because once it drifts it starts rejecting good camera readings.

| Test | Method | Heading error, degrees | Average of each run's worst error, cm | Single worst error, cm |
| --- | --- | --- | --- | --- |
| Normal | Wheels and gyro | 2.52 | 23.9 | 63.4 |
| Normal | Fixed EKF | 1.21 | 5.2 | 11.4 |
| Normal | Adaptive EKF | 1.31 | 5.3 | 13.8 |
| Normal | Network | 1.26 | 5.3 | 15.0 |
| Moderate | Wheels and gyro | 6.02 | 51.6 | 153.7 |
| Moderate | Fixed EKF | 3.21 | 10.1 | 22.5 |
| Moderate | Adaptive EKF | 4.05 | 12.1 | 41.2 |
| Moderate | Network | 3.57 | 10.6 | 39.6 |
| Severe | Wheels and gyro | 12.04 | 89.0 | 243.4 |
| Severe | Fixed EKF | 7.84 | 26.5 | 125.0 |
| Severe | Adaptive EKF | 9.41 | 28.0 | 120.8 |
| Severe | Network | 9.06 | 31.2 | 139.1 |

### Getting lost and recovering

A run is lost when its error goes over the limit after a fault starts. It has recovered once the error stays under the limit for a full second. Out of 100 runs each:

| Fault | Limit | Method | Never lost it | Lost it, recovered | Lost it for good |
| --- | --- | --- | --- | --- | --- |
| Wheel slip | 0.15 m | Wheels and gyro | 10 | 9 | 81 |
| Wheel slip | 0.15 m | Fixed EKF | 100 | 0 | 0 |
| Wheel slip | 0.15 m | Adaptive EKF | 100 | 0 | 0 |
| Wheel slip | 0.15 m | Network | 100 | 0 | 0 |
| Wheel slip | 0.05 m | Wheels and gyro | 0 | 9 | 91 |
| Wheel slip | 0.05 m | Fixed EKF | 93 | 6 | 1 |
| Wheel slip | 0.05 m | Adaptive EKF | 89 | 4 | 7 |
| Wheel slip | 0.05 m | Network | 89 | 8 | 3 |
| Gyro drift | 0.15 m | Wheels and gyro | 2 | 9 | 89 |
| Gyro drift | 0.15 m | Fixed EKF | 91 | 1 | 8 |
| Gyro drift | 0.15 m | Adaptive EKF | 45 | 1 | 54 |
| Gyro drift | 0.15 m | Network | 73 | 3 | 24 |
| Gyro drift | 0.05 m | Wheels and gyro | 0 | 12 | 88 |
| Gyro drift | 0.05 m | Fixed EKF | 23 | 26 | 51 |
| Gyro drift | 0.05 m | Adaptive EKF | 13 | 9 | 78 |
| Gyro drift | 0.05 m | Network | 18 | 17 | 65 |
| Camera failure | 0.15 m | Wheels and gyro | 23 | 13 | 64 |
| Camera failure | 0.15 m | Fixed EKF | 100 | 0 | 0 |
| Camera failure | 0.15 m | Adaptive EKF | 98 | 2 | 0 |
| Camera failure | 0.15 m | Network | 100 | 0 | 0 |
| Camera failure | 0.05 m | Wheels and gyro | 0 | 15 | 85 |
| Camera failure | 0.05 m | Fixed EKF | 37 | 63 | 0 |
| Camera failure | 0.05 m | Adaptive EKF | 47 | 52 | 1 |
| Camera failure | 0.05 m | Network | 44 | 56 | 0 |

The 0.05 m limit is extra. I added it after a small trial run showed that the fixed filters almost never reach 0.15 m, and before the full run.

### Speed

Measured per step on an Apple M4 Max with Python 3.11, including the network's own work. This says nothing about how fast it would run on a robot.

| Method | Median, µs per step | 95th percentile, µs |
| --- | --- | --- |
| Wheels and gyro | 1.9 | 2.0 |
| Fixed EKF | 71.9 | 100.9 |
| Adaptive EKF | 81.5 | 114.8 |
| Network | 129.8 | 174.9 |

## Numbers to stop using

If any of these are still in a paper, poster or slide, replace them.

| Old number or claim | Use this instead |
| --- | --- |
| Average errors of 241 / 238 / 744 cm (EKF), 209 / 224 / 246 cm (adaptive) and 256 / 253 / 252 cm (network) | The corrected results above |
| The network improves on the EKF | It doesn't. See [FILTER_STUDY.md](FILTER_STUDY.md) for the one that does |
| ANOVA F = 12.07, p = 7.1e-8 | The per-test comparisons above |
| t = -1.73, p = 0.084 against the EKF, and t = 58.4, p = 0.0 against the adaptive EKF | The per-test comparisons above |
| Recovery times of 10.50, 10.45 and 10.93 s | The recovery counts above |
| Network test error (MSE) of 0.0054 | 0.0258, against 0.0823 for always guessing the average |
| Trained on 100,000 samples | 70,000 for training, 15,000 for validation, 15,000 for testing |
| Lighting and occlusion as inputs | How many points the camera reports, and whether the sonar has a usable echo |
| 0.74 ms and 1.12 ms per step | The speeds above |
| Dead reckoning uses only the wheels | It uses the wheels and the gyro |

The old outputs are in `archive/2026-10-31_historical_fa2e656/`.

## Figures

All five were redrawn from the corrected runs, as PNG and PDF.

| Figure | What it shows |
| --- | --- |
| [fig_training_curves](figures/fig_training_curves.png) ([PDF](figures/fig_training_curves.pdf)) | Training and validation error per epoch |
| [fig_rmse_comparison](figures/fig_rmse_comparison.png) ([PDF](figures/fig_rmse_comparison.pdf)) | The three main tests, with 95% confidence intervals |
| [fig_wheel_slip_error](figures/fig_wheel_slip_error.png) ([PDF](figures/fig_wheel_slip_error.pdf)) | One run with slipping wheels |
| [fig_camera_failure_error](figures/fig_camera_failure_error.png) ([PDF](figures/fig_camera_failure_error.pdf)) | One run with a blind camera |
| [fig_camera_failure_confidence](figures/fig_camera_failure_confidence.png) ([PDF](figures/fig_camera_failure_confidence.pdf)) | The network's scores in that same run |

## Limits

- It's a simulation: an empty rectangular room, one sonar beam, and a camera that gives a position directly.
- The filters assume independent noise, but gyro drift, slip and bad echoes aren't independent from step to step. That is why they get too confident.
- No filter estimates gyro drift, and they all know exactly how the simulated motors behave.
- The network was trained on inputs from a filter that trusted every sensor normally, so its own inputs look a bit different once it takes over.
- The new path and fault is a single case.
- I moved the starting points and made the room bigger so the robot wouldn't leave it. The paths and fault times are the original ones.

## Reproduce it

```bash
python reproduce.py
```

This runs the tests, training, evaluation, statistics, timing and figures in about 5 minutes. `results/run_manifest.json` has the package versions, seeds and file hashes for this run (`6faade15c2f6a3cd`). I first ran it in October and again in December from a clean copy, and all 9,500 trial records came out identical.

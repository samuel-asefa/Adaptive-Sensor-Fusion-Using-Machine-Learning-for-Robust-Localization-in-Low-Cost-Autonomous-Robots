# Training the network through the filter

My first network was supposed to help a Kalman filter by scoring how good each sensor reading was. It made things worse ([RESEARCH_CORRECTIONS.md](RESEARCH_CORRECTIONS.md) has that study). Here I keep the same filter, inputs and layer sizes, and train the network on how far off the robot is over a whole drive.

In the hardest test the average position error drops from 10.63 cm with the plain filter, and 16.11 cm with the old network, to **4.58 cm**. The new network has the lowest error in six of the seven tests. When the camera is blind the whole time, no method clearly wins. A lot of the gain comes from better settings alone: tuning four fixed numbers the same way already reaches 5.92 cm.

All of this is simulated. You can play with it in the [lab](https://samuel-asefa.github.io/Adaptive-Sensor-Fusion-Using-Machine-Learning-for-Robust-Localization-in-Low-Cost-Autonomous-Robots/lab/).

## What changed

The old network gives each sensor a score between 0 and 1. The new one outputs a multiplier for each sensor's noise setting in the filter, anywhere from 0.05 to 400. A bigger multiplier means the filter trusts that sensor less.

To train it I wrote a version of the filter that PyTorch can differentiate (`src/ml/filter_training.py`). It runs a full 250-step drive, including the way each choice changes the network's own next inputs, and then backpropagates this loss:

> average of log(position error over the drive) + 0.02 × average negative log-likelihood of the position error

The second term pushes the filter to be realistic about its own uncertainty. The tests check that this copy matches the NumPy filter used everywhere else to within 1e-9.

|  | Old network | New network |
| --- | --- | --- |
| Inputs, layers, outputs | 12, 32 and 16, 4 | 12, 32 and 16, 4 |
| BatchNorm and dropout | Yes | No |
| Learns from | The error of each reading | The position error over the drive |
| Training drives | 280 | The same 280 |
| Parameters | 1,108 | 1,012 |

I added two more methods to keep the comparison fair. The tuned filter has four fixed multipliers trained with the same loss on the same drives. It ended up at 5.0 for the wheels, 113 for the gyro, 2.3 for the sonar and 2.8 for the camera. The camera rule is the plain filter with the simulator's real camera noise formula typed in.

I picked the training settings using validation drives and separate development seeds, trained three networks with different random seeds, and kept the one with the best validation loss. My first tuned filter was still improving when its training ended, so I trained it again for longer. All of that happened before I ran the tests below.

## Results

Each test has 500 runs, and every method gets the same sensor readings in each run. None of the seeds were used before. Nothing diverged. The exact protocol and code hashes are in `results/filter_study/protocol.json` (run `f9a1190d6c0502dc`).

Average position error in centimeters, with 95% confidence intervals:

| Test | Wheels and gyro | Kalman filter | Self-adjusting filter | Old network | Camera rule | Tuned filter | New network |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Easy | 14.92 [14.33, 15.51] | 1.75 [1.72, 1.77] | 1.92 [1.86, 1.97] | 1.87 [1.83, 1.91] | 1.63 [1.60, 1.65] | 1.77 [1.75, 1.79] | **1.48 [1.46, 1.50]** |
| Medium | 29.73 [28.69, 30.77] | 3.90 [3.81, 3.99] | 5.41 [5.14, 5.68] | 5.20 [4.96, 5.45] | 4.50 [4.36, 4.64] | 3.02 [2.98, 3.05] | **2.64 [2.60, 2.68]** |
| Hardest | 48.13 [46.38, 49.88] | 10.63 [10.09, 11.18] | 13.69 [12.82, 14.56] | 16.11 [15.03, 17.20] | 12.03 [11.31, 12.76] | 5.92 [5.79, 6.05] | **4.58 [4.48, 4.68]** |
| Wheel slip | 19.71 [19.06, 20.36] | 1.81 [1.78, 1.84] | 1.99 [1.93, 2.04] | 1.97 [1.93, 2.01] | 1.69 [1.66, 1.72] | 1.78 [1.76, 1.80] | **1.51 [1.49, 1.53]** |
| Gyro drift | 23.30 [22.21, 24.38] | 4.58 [4.32, 4.85] | 10.43 [9.65, 11.20] | 6.98 [6.37, 7.58] | 4.27 [4.02, 4.52] | 1.93 [1.89, 1.96] | **1.62 [1.60, 1.65]** |
| Camera blind | 14.85 [14.27, 15.44] | 2.86 [2.76, 2.95] | 2.86 [2.75, 2.97] | **2.80 [2.70, 2.89]** | 2.81 [2.72, 2.91] | 3.05 [2.96, 3.14] | 2.96 [2.86, 3.06] |
| New path and fault | 25.47 [24.58, 26.35] | 5.34 [5.15, 5.54] | 9.18 [8.64, 9.72] | 8.35 [7.82, 8.87] | 6.99 [6.70, 7.28] | 3.42 [3.38, 3.46] | **2.64 [2.59, 2.68]** |

How the new network compares, run by run. Negative means it was closer:

| Test | Against tuned filter, cm | Closer in | p (t-test / Wilcoxon) | Against Kalman filter, cm | Closer in | p (t-test / Wilcoxon) |
| --- | --- | --- | --- | --- | --- | --- |
| Easy | -0.29 [-0.30, -0.28] | 97% | 10^-162 / 10^-81 | -0.27 [-0.29, -0.24] | 87% | 10^-70 / 10^-67 |
| Medium | -0.38 [-0.40, -0.35] | 92% | 10^-124 / 10^-76 | -1.26 [-1.34, -1.18] | 98% | 10^-112 / 10^-82 |
| Hardest | -1.34 [-1.44, -1.23] | 90% | 10^-87 / 10^-72 | -6.05 [-6.58, -5.52] | 98% | 10^-77 / 10^-81 |
| Wheel slip | -0.27 [-0.28, -0.25] | 96% | 10^-139 / 10^-79 | -0.30 [-0.32, -0.27] | 90% | 10^-86 / 10^-72 |
| Gyro drift | -0.30 [-0.32, -0.29] | 97% | 10^-147 / 10^-81 | -2.96 [-3.22, -2.71] | 99% | 10^-78 / 10^-82 |
| Camera blind | -0.09 [-0.17, -0.02] | 59% | not significant / 0.002 | +0.10 [-0.03, +0.23] | 47% | not significant / not significant |
| New path and fault | -0.79 [-0.83, -0.74] | 95% | 10^-141 / 10^-76 | -2.70 [-2.89, -2.52] | 98% | 10^-104 / 10^-82 |

The p-values are Holm-adjusted for the five comparisons in each test. The camera-blind row doesn't prove the methods are equal, since I didn't test for that.

A filter also reports how unsure it is. This table shows how well that matches its real error. A value of 2 is right on, and higher means it's too confident:

| Test | Kalman filter | Self-adjusting filter | Old network | Camera rule | Tuned filter | New network |
| --- | --- | --- | --- | --- | --- | --- |
| Easy | 3.3 | 5.4 | 2.6 | 3.4 | 1.0 | 1.9 |
| Medium | 20.9 | 16.4 | 19.6 | 11.6 | 2.9 | 2.4 |
| Hardest | 110.3 | 32.4 | 74.8 | 64.9 | 7.4 | 2.4 |
| Wheel slip | 3.4 | 5.5 | 2.7 | 3.5 | 1.0 | 2.0 |
| Gyro drift | 59.9 | 134.7 | 53.1 | 63.1 | 1.2 | 2.4 |
| Camera blind | 2.8 | 3.4 | 2.0 | 3.0 | 1.0 | 1.9 |
| New path and fault | 46.2 | 40.0 | 40.5 | 35.3 | 4.0 | 2.9 |

The three training seeds gave nearly the same result (average error, cm):

| Test | Seed 1 (used) | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Easy | 1.48 | 1.47 | 1.47 |
| Medium | 2.64 | 2.64 | 2.65 |
| Hardest | 4.58 | 4.63 | 4.57 |
| Wheel slip | 1.51 | 1.51 | 1.52 |
| Gyro drift | 1.62 | 1.59 | 1.60 |
| Camera blind | 2.96 | 2.89 | 2.94 |
| New path and fault | 2.64 | 2.72 | 2.70 |

## Why the old network lost

`explain_filter_network.py` takes one network, gives it the other's setting for a single sensor, and runs the test again. Average error in centimeters over 200 runs each, on separate seeds:

| Test | Network | As trained | Swap wheels | Swap gyro | Swap sonar | Swap camera |
| --- | --- | --- | --- | --- | --- | --- |
| Easy | Old | 1.86 | 1.83 | 1.64 | 1.80 | 1.59 |
| Easy | New | 1.46 | 1.46 | 1.55 | 1.52 | 1.57 |
| Medium | Old | 5.12 | 5.04 | 3.26 | 5.08 | 3.80 |
| Medium | New | 2.56 | 2.74 | 3.95 | 2.68 | 3.23 |
| Hardest | Old | 15.07 | 16.01 | 6.74 | 14.11 | 10.20 |
| Hardest | New | 4.44 | 5.37 | 11.39 | 5.17 | 6.64 |
| Gyro drift | Old | 6.75 | 6.84 | 1.92 | 8.32 | 3.67 |
| Gyro drift | New | 1.60 | 1.59 | 4.43 | 1.71 | 2.55 |

In the hardest test, giving the old network the new one's gyro setting closes 78% of the gap between them.

One gyro reading is only slightly wrong, so a network that scores readings one by one keeps using it. The old network's typical gyro multiplier is 1.5. Over a drive those errors build up in the robot's heading, and training on whole drives makes that visible. The new network's typical gyro multiplier is 123, so it mostly ignores the gyro and relies on the motor commands and the camera.

It also worked out how camera error depends on how much the camera can see, which I never told it (median, with the middle half of values):

| Points in view | Real error, cm | New network, cm | Old network, cm |
| --- | --- | --- | --- |
| 15 | 18.2 | 19.4 (17.8 to 21.1) | 14.6 (9.6 to 27.6) |
| 24 | 17.1 | 17.3 (15.9 to 18.7) | 13.3 (9.1 to 24.4) |
| 34 | 15.9 | 15.3 (14.1 to 16.6) | 12.4 (8.6 to 21.8) |
| 46 | 14.4 | 13.2 (12.2 to 14.3) | 11.1 (8.2 to 18.5) |
| 63 | 12.4 | 11.9 (11.2 to 12.7) | 9.6 (7.7 to 13.2) |
| 77 | 10.8 | 10.0 (9.4 to 10.7) | 8.6 (7.3 to 11.2) |
| 91 | 9.0 | 8.2 (7.6 to 8.8) | 7.9 (6.9 to 9.7) |
| 108 | 7.1 | 6.2 (5.7 to 6.8) | 7.2 (6.4 to 8.2) |
| 122 | 5.3 | 4.8 (4.5 to 5.2) | 6.4 (6.0 to 7.2) |
| 136 | 3.6 | 4.0 (3.7 to 4.2) | 6.0 (5.7 to 6.3) |

For sonar its typical multiplier is 0.19 on good echoes and 10.6 on bad ones.

## Letting the guess drive

In the tests above the robot follows fixed commands. `site/tools/closed-loop.mjs` makes it follow a figure-eight using only one method's guess for 120 seconds. Something breaks at 5 seconds and stays broken. These are the drives, out of 200, that hit a wall:

| What breaks after 5 s | Wheels and gyro | Kalman filter | Self-adjusting filter | Old network | Tuned filter | New network |
| --- | --- | --- | --- | --- | --- | --- |
| Nothing | 7 | 0 | 54 | 17 | 0 | 0 |
| Gyro drifts | 198 | 183 | 199 | 197 | 102 | 14 |
| Every sensor is noisy | 199 | 155 | 192 | 192 | 53 | 10 |
| Slip, drift and bad echoes | 200 | 179 | 200 | 200 | 103 | 23 |
| Lights out | 7 | 42 | 2 | 13 | 0 | 0 |

This part runs on the JavaScript version from the website. Its filters are tested against the Python ones, but its random numbers are different, so these aren't the same runs. The faults also last much longer than anything in training.

## Limits

- It's a simulation with simplified sensors. Nothing here has run on a real robot.
- The gyro failed often in training, so the network learned to mostly ignore it. On a robot with a good gyro that would be a mistake. In the hardest test its gyro multiplier often sits at the maximum of 400.
- With the camera fully blind there is no clear gain. With everything broken and the lights off, every method hit a wall in at least 9 of 12 drives when I tried it in the lab (that check isn't in the saved results).
- Only one test uses a path and a fault the network never saw.
- Every filter knows exactly how the simulated motors behave, and none of them estimates gyro drift. Estimating it is the usual fix, and a filter that does would be harder to beat.

## Run it

```bash
python train_filter_network.py
python run_filter_study.py
python explain_filter_network.py
node site/tools/closed-loop.mjs
python export_site_data.py
```

Training takes about 10 minutes on an M4 Max and the rest about 7 minutes together. I ran the training and the tests a second time from a clean copy, and got the same network and the same 31,500 trial records.

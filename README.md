# Adaptive Sensor Fusion

**A small robot with four cheap sensors, and a neural network that learns how much to trust each one.** It's a simulation, and you can break the sensors yourself in a 3D lab.

### [Open the site](https://samuel-asefa.github.io/Adaptive-Sensor-Fusion-Using-Machine-Learning-for-Robust-Localization-in-Low-Cost-Autonomous-Robots/)

It runs in your browser with nothing to install.

<a href="https://samuel-asefa.github.io/Adaptive-Sensor-Fusion-Using-Machine-Learning-for-Robust-Localization-in-Low-Cost-Autonomous-Robots/lab/"><img src="docs/images/lab.webp" alt="The 3D lab with slipping wheels and a drifting gyro. Colored outlines show where each method thinks the robot is." width="1600"></a>

[Lab](https://samuel-asefa.github.io/Adaptive-Sensor-Fusion-Using-Machine-Learning-for-Robust-Localization-in-Low-Cost-Autonomous-Robots/lab/) · [Full study](FILTER_STUDY.md) · [What was wrong with the first version](RESEARCH_CORRECTIONS.md)

## What it's about

The robot has wheel encoders, a gyro, a sonar and a camera. They're all a little wrong, and sometimes one of them fails. A Kalman filter mixes their readings into one position, but it has to decide how much to trust each sensor. I wanted to see if a small network could make that call better than fixed settings.

My first network made it worse. I had trained it to score every reading on its own, and in the hardest test it was off by 16.1 cm on average, while the plain filter was off by 10.6 cm. So I trained a network with the same inputs and layer sizes on whole drives, sending the position error back through all 250 steps of the filter. That one was off by 4.6 cm.

![Four robots with 500 colored dots around each one. The new network's dots stay closest to the robot.](docs/images/swarm.webp)

*The hardest test, 500 times. Each dot is where one run thought the robot was.*

## Results

Each test has 500 runs that weren't used for training or tuning, and every method gets the same sensor readings.

| Average error, cm | Kalman filter | Old network | Tuned filter | New network |
| --- | --- | --- | --- | --- |
| Easy: good light, clean sensors | 1.7 | 1.9 | 1.8 | **1.5** |
| Medium: more noise, 3 s of wheel slip | 3.9 | 5.2 | 3.0 | **2.6** |
| Hardest: slip, drift, then darkness | 10.6 | 16.1 | 5.9 | **4.6** |
| Wheels slip for 5 s | 1.8 | 2.0 | 1.8 | **1.5** |
| Gyro drifts for 8 s | 4.6 | 7.0 | 1.9 | **1.6** |
| Camera blind for 7 s | 2.9 | 2.8 | 3.1 | 3.0 |
| A path and a fault it never trained on | 5.3 | 8.3 | 3.4 | **2.6** |

The tuned filter has no network. It's the same Kalman filter with four settings trained the same way, and it accounts for a lot of the improvement. With the camera blind, no method clearly wins.

Most of the difference comes from the gyro. Each gyro reading is only slightly wrong, so the old network kept using it, but over a drive those errors turn the robot the wrong way. The new network learned to mostly ignore it.

I also let each method steer the robot around a loop for two minutes with a drifting gyro. The plain filter hit a wall in 183 of 200 drives, the tuned filter in 102, and the new network in 14.

### What this doesn't show

Nothing here has run on a real robot. I also haven't compared it with a filter that estimates gyro drift, which is the usual fix and would be harder to beat. The network only knows this robot's sensors, so a better gyro would mean training it again. The rest of the limits are in [FILTER_STUDY.md](FILTER_STUDY.md#limits).

## Run it

I used Python 3.11.

```bash
git clone https://github.com/samuel-asefa/Adaptive-Sensor-Fusion-Using-Machine-Learning-for-Robust-Localization-in-Low-Cost-Autonomous-Robots.git
cd Adaptive-Sensor-Fusion-Using-Machine-Learning-for-Robust-Localization-in-Low-Cost-Autonomous-Robots
pip install -r requirements.txt
```

To train the new network and test it (about 15 minutes on an M4 Max):

```bash
python train_filter_network.py
python run_filter_study.py
python explain_filter_network.py
```

To redo the first study with the old network, including its figures (about 5 minutes):

```bash
python reproduce.py
```

To open the site on your own computer, run this and go to <http://localhost:8080>:

```bash
python3 -m http.server 8080 --directory site
```

To run the tests (the site's need Node 22 or newer):

```bash
python -m pytest
cd site && npm test
```

## What's in here

| Folder | Contents |
| --- | --- |
| `src/robot`, `src/sensors`, `src/simulation` | The simulated robot, its sensors, the room and the tests |
| `src/fusion` | Every filter in the comparison |
| `src/ml` | Both networks and how they're trained |
| `src/evaluation` | Statistics and figures |
| `results`, `figures`, `models`, `data` | Everything the scripts produce |
| `site` | The website and lab, in plain JavaScript with three.js |
| `tests` | Python tests |
| `archive` | Output from the first version, which had bugs. Don't use those numbers |

The lab runs JavaScript copies of the simulator, the filters and both networks. The site's tests replay recorded Python runs and check that the filters match at every step.

## Credits

Made by [Samuel Asefa](https://github.com/samuel-asefa). The 3D scenes use [three.js](https://threejs.org), and the fonts are Gabarito and Figtree.

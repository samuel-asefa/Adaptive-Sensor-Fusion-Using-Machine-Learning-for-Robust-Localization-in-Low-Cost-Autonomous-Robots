# Adaptive Sensor Fusion for Autonomous Robots

A simulation framework for adaptive sensor fusion using machine learning. This project combines an Extended Kalman Filter (EKF) with a lightweight neural network to estimate sensor reliability dynamically during operation, improving localization robustness for low-cost robots.

## Setup

Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

**1. Train the Neural Network**
Generates simulation data and trains the confidence-estimating model:
```bash
python train.py
```

**2. Run the Simulations**
Runs batch simulations across normal and degraded sensor scenarios:
```bash
python run_simulation.py
```

**3. Generate Figures**
Creates the graphs used in the research paper from the simulation results:
```bash
python generate_figures.py
```

*Results are saved in the `results/` directory, and figures are exported to `figures/`.*

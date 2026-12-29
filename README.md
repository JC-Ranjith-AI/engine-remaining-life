# Engine Remaining Useful Life Prediction (NASA C-MAPSS)

I built a model that reads a jet engine's sensor history and predicts how many more cycles it can run before it fails.

## Why I built it
If a part is replaced too early, money is wasted. If it is replaced too late, the engine can fail. A good estimate of the remaining life lets the maintenance team plan the repair at the right time. My first project predicted whether a machine would fail. This one goes a step further and predicts when.

## Data
I used NASA's [C-MAPSS turbofan engine data](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data), subset FD001. It has 100 engines that run from new until they fail (training) and 100 other engines whose data stops some time before failure (test). NASA gives the true remaining life for each test engine. Each row is one cycle with 3 operating settings and 21 sensors. The data comes from NASA's engine simulation, not from real airline engines.

## What I did
1. Made the target column: for each row, cycles left = the engine's last cycle minus the current cycle.
2. Dropped sensors that never change in FD001, which left 14 sensors.
3. Capped the remaining life at 125 cycles. A new engine looks healthy whether it has 300 or 200 cycles left, so the model can't tell those apart. Capping tells it "healthy, at least 125 left" and lets it focus on the part where wear shows.
4. Split training and validation by engine (80 and 20 engines), not by row. Rows from the same engine are almost the same, so a row split would leak information and make the score look better than it is.
5. Added rolling features for each sensor using only past cycles: the average and the slope over the last W cycles. I chose W = 40 by comparing 5, 10, 20, 30, 40 and 50 on the validation engines.
6. Compared a baseline (always predict the average), linear regression and gradient boosting.
7. Trained the final model on all 100 engines and checked it once on NASA's test set.
8. Looked at late vs early predictions. A late prediction (more life than the engine really has) is the dangerous mistake.
9. Tried a simple LSTM on the last 30 cycles as an extra.

## Results
Validation (20 held-out engines), RMSE in cycles:
- Baseline: 41.7
- Gradient boosting on raw sensors: 16.8
- Gradient boosting with rolling features: 10.9

NASA test set (100 engines, prediction at each engine's last cycle):
- Gradient boosting with rolling features: RMSE 12.7 against the capped true life (13.8 against the raw true life). The baseline gets 41.9.
- 62 predictions were late and 38 were early. Taking 5 cycles off every prediction cut the late ones to 35, and RMSE stayed about the same (12.7).
- The simple LSTM got RMSE 14.7. It was trained on 80 engines, so this is not a fully equal comparison.
- The most useful features were the slopes of sensors s_12, s_4 and s_11. The trend mattered more than the single reading.

These numbers come from my run. The gradient boosting numbers should be the same on every run; the LSTM can change a little.

## How to run
Open `engine_rul_prediction.ipynb` in Google Colab and choose Runtime > Run all. The data downloads automatically (from NASA, or from a public GitHub copy of the same files if NASA's link doesn't work).

## Tools
Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, TensorFlow/Keras

## Limits and next steps
FD001 is the easiest subset, with one flight condition and one fault type. Next I want to try FD002 and FD004, where the sensors need to be normalised for six flight conditions, tune the cap and window together, and give a range ("20 to 35 cycles left") instead of one number.

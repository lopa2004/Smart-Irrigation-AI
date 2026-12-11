
import pickle
from pathlib import Path

import joblib
import pandas as pd

from greenhouse import Greenhouse


# Load the trained ML model
model_path = Path("models/irrigation_model.joblib")
q_table_path = Path("q_table.pkl")

if not model_path.exists():
    raise FileNotFoundError(
        "ML model missing. Run python train_ml_model.py first."
    )

if not q_table_path.exists():
    raise FileNotFoundError(
        "Q-table missing. Run python q_learning.py first."
    )

saved_model = joblib.load(model_path)
model = saved_model["model"]
features = saved_model["features"]

with open(q_table_path, "rb") as file:
    q_table = pickle.load(file)


# Same action order used when training Q-Learning
ACTIONS = [
    (False, False),  # Pump OFF, Fan OFF
    (True, False),   # Pump ON, Fan OFF
    (False, True),   # Pump OFF, Fan ON
    (True, True),    # Pump ON, Fan ON
]


def get_state_key(state):
    moisture = state["soil_moisture"]
    temperature = state["temperature"]

    if moisture < 40:
        moisture_level = 0
    elif moisture <= 70:
        moisture_level = 1
    else:
        moisture_level = 2

    if temperature < 20:
        temperature_level = 0
    elif temperature <= 30:
        temperature_level = 1
    else:
        temperature_level = 2

    return (moisture_level, temperature_level)


def main():
    print("\nSMART IRRIGATION HYBRID CONTROLLER")
    print("=" * 40)

    print("\nEnter numerical values matching the dataset.")
    print("CropType must use the numeric code in the dataset.")

    crop_type = int(input("CropType: "))
    crop_days = float(input("CropDays: "))
    soil_moisture = float(input("Soil Moisture: "))
    soil_temperature = float(input("Soil Temperature: "))
    temperature = float(input("Temperature: "))
    humidity = float(input("Humidity: "))

    # Step 1: ML predicts irrigation requirement
    sensor_data = pd.DataFrame(
        [[
            crop_type,
            crop_days,
            soil_moisture,
            soil_temperature,
            temperature,
            humidity,
        ]],
        columns=features,
    )

    ml_prediction = int(model.predict(sensor_data)[0])

    print("\n--- ML Prediction ---")
    if ml_prediction == 1:
        print("Prediction: Irrigation required")
    else:
        print("Prediction: Irrigation not required")

    # Step 2: Set the simulation to the entered readings
    greenhouse = Greenhouse()
    greenhouse.temperature = temperature
    greenhouse.soil_moisture = soil_moisture
    greenhouse.humidity = humidity
    greenhouse.water_used = 0.0

    state = get_state_key(greenhouse.get_state())

    # Step 3: Q-Learning chooses an action compatible
    # with the ML pump recommendation.
    allowed_indices = [
        i for i, (pump, fan) in enumerate(ACTIONS)
        if pump == (ml_prediction == 1)
    ]

    best_index = max(
        allowed_indices,
        key=lambda i: q_table[state][i],
    )

    pump, fan = ACTIONS[best_index]

    print("\n--- Hybrid Controller Decision ---")
    print("Water pump:", "ON" if pump else "OFF")
    print("Cooling fan:", "ON" if fan else "OFF")

    # Step 4: Apply the action to the virtual greenhouse
    next_state, reward = greenhouse.step(
        water_pump=pump,
        fan=fan,
    )

    print("\n--- Simulated Greenhouse Result ---")
    print("Temperature:", next_state["temperature"])
    print("Soil Moisture:", next_state["soil_moisture"])
    print("Humidity:", next_state["humidity"])
    print("Water Used:", next_state["water_used"])
    print("Reward:", reward)


if __name__ == "__main__":
    main()


from greenhouse import Greenhouse

greenhouse = Greenhouse()

print("SMART GREENHOUSE SIMULATION")
print("-" * 40)

for step in range(1, 11):
    state, reward = greenhouse.step(
        water_pump=(step % 3 == 0),
        fan=(step % 2 == 0),
    )

    print(f"\nStep: {step}")
    print("Temperature:", state["temperature"])
    print("Soil Moisture:", state["soil_moisture"])
    print("Humidity:", state["humidity"])
    print("Water Used:", state["water_used"])
    print("Reward:", reward)

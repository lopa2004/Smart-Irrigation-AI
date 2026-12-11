
class Greenhouse:
    def __init__(self):
        self.temperature = 30.0
        self.soil_moisture = 35.0
        self.humidity = 55.0
        self.water_used = 0.0

    def reset(self):
        self.temperature = 30.0
        self.soil_moisture = 35.0
        self.humidity = 55.0
        self.water_used = 0.0

        return self.get_state()

    def get_state(self):
        return {
            "temperature": round(self.temperature, 1),
            "soil_moisture": round(self.soil_moisture, 1),
            "humidity": round(self.humidity, 1),
            "water_used": round(self.water_used, 1),
        }

    def step(self, water_pump, fan):
        # Water pump adds moisture to the soil
        if water_pump:
            self.soil_moisture += 15
            self.water_used += 1

        # Fan reduces temperature
        if fan:
            self.temperature -= 3
            self.humidity -= 2

        # Natural environmental changes
        self.temperature += 1
        self.soil_moisture -= 3
        self.humidity += 1

        # Keep values within reasonable limits
        self.temperature = max(
            10, min(45, self.temperature)
        )
        self.soil_moisture = max(
            0, min(100, self.soil_moisture)
        )
        self.humidity = max(
            10, min(100, self.humidity)
        )

        # Simple reward for learning later
        reward = 0

        if 40 <= self.soil_moisture <= 70:
            reward += 2
        else:
            reward -= 2

        if 20 <= self.temperature <= 30:
            reward += 2
        else:
            reward -= 2

        if water_pump:
            reward -= 0.5  # Water-use penalty

        if fan:
            reward -= 0.5  # Electricity-use penalty

        return self.get_state(), reward


import random
import pickle

from greenhouse import Greenhouse


# AI learning settings
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.9
EPSILON = 0.2
EPISODES = 500

# Four possible actions:
# 0 = Pump OFF, Fan OFF
# 1 = Pump ON,  Fan OFF
# 2 = Pump OFF, Fan ON
# 3 = Pump ON,  Fan ON

ACTIONS = [
    (False, False),
    (True, False),
    (False, True),
    (True, True),
]


def get_state_key(state):
    """Convert greenhouse readings into a small state."""

    moisture = state["soil_moisture"]
    temperature = state["temperature"]

    if moisture < 40:
        moisture_level = 0       # Dry
    elif moisture <= 70:
        moisture_level = 1       # Good
    else:
        moisture_level = 2       # Wet

    if temperature < 20:
        temperature_level = 0    # Cool
    elif temperature <= 30:
        temperature_level = 1    # Comfortable
    else:
        temperature_level = 2    # Hot

    return (moisture_level, temperature_level)


# Create Q-table
q_table = {}

for moisture in range(3):
    for temperature in range(3):
        q_table[(moisture, temperature)] = [0.0] * 4


# Train the agent
for episode in range(EPISODES):

    greenhouse = Greenhouse()
    state = get_state_key(greenhouse.reset())

    total_reward = 0

    for step in range(50):

        # Exploration: sometimes try a random action
        if random.random() < EPSILON:
            action_index = random.randrange(len(ACTIONS))
        else:
            # Exploitation: choose the best-known action
            values = q_table[state]
            best_value = max(values)

            best_actions = [
                i for i, value in enumerate(values)
                if value == best_value
            ]

            action_index = random.choice(best_actions)

        water_pump, fan = ACTIONS[action_index]

        next_readings, reward = greenhouse.step(
            water_pump=water_pump,
            fan=fan,
        )

        next_state = get_state_key(next_readings)

        # Q-Learning update
        old_value = q_table[state][action_index]
        future_value = max(q_table[next_state])

        new_value = old_value + LEARNING_RATE * (
            reward
            + DISCOUNT_FACTOR * future_value
            - old_value
        )

        q_table[state][action_index] = new_value

        state = next_state
        total_reward += reward

    if (episode + 1) % 100 == 0:
        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Total Reward: {total_reward:.2f}"
        )


# Save the trained Q-table
with open("q_table.pkl", "wb") as file:
    pickle.dump(q_table, file)

print("\nTraining completed!")
print("Trained Q-table saved as q_table.pkl")

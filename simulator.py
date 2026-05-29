
import numpy as np
import pandas as pd

def generate_smartgrid_data(samples=2000):
    np.random.seed(42)

    time = np.arange(samples)

    voltage = 1.0 + 0.02 * np.sin(time / 20)
    frequency = 50 + 0.05 * np.sin(time / 15)
    power_flow = 100 + 5 * np.sin(time / 25)
    breaker = np.ones(samples)

    attack = np.zeros(samples)

    # False Data Injection attack
    for i in range(min(500, samples), min(700, samples)):
        voltage[i] += np.random.uniform(0.10, 0.18)
        power_flow[i] += np.random.uniform(20, 30)
        attack[i] = 1

    # Breaker manipulation attack
    for i in range(min(1200, samples), min(1350, samples)):
        breaker[i] = 0
        frequency[i] -= np.random.uniform(0.5, 1.5)
        attack[i] = 1

    # Load altering attack
    for i in range(min(1600, samples), min(1750, samples)):
        power_flow[i] += np.random.uniform(30, 50)
        frequency[i] += np.random.uniform(0.2, 0.8)
        attack[i] = 1

    # Physics-informed residual
    residual = abs(power_flow - (voltage * 100))

    df = pd.DataFrame({
        "time": time,
        "voltage": voltage,
        "frequency": frequency,
        "power_flow": power_flow,
        "breaker": breaker,
        "physics_residual": residual,
        "attack": attack
    })

    return df

if __name__ == "__main__":
    df = generate_smartgrid_data()
    df.to_csv("dataset.csv", index=False)
    print("Dataset generated")

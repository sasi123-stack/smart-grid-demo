
from simulator import generate_smartgrid_data
from model import PhysicsInformedDetector

df = generate_smartgrid_data()

detector = PhysicsInformedDetector()

acc, report = detector.train(df)

detector.save()

df.to_csv("dataset.csv", index=False)

print("\nModel Training Completed")
print(f"Accuracy: {acc:.4f}")
print(report)

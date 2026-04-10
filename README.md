# OOP Model Training Framework

A Python project demonstrating core Object-Oriented Programming concepts through a simple ML model training pipeline.

## Concepts Demonstrated

| Concept | Where Used |
|---|---|
| **Abstraction** | `BaseModel` (ABC with abstract methods) |
| **Inheritance** | `LinearRegressionModel`, `NeuralNetworkModel` extend `BaseModel` |
| **Composition** | `BaseModel` HAS-A `ModelConfig` object |
| **Aggregation** | `Trainer` USES a `DataLoader` externally |
| **Polymorphism** | `Trainer.run()` works with any `BaseModel` subclass |
| **Magic methods** | `ModelConfig.__repr__()` |
| **Class attributes** | `BaseModel.model_count` (shared across instances) |

## Classes

### `ModelConfig`
Stores hyperparameters for a model.
- `model_name`, `learning_rate`, `epochs`
- `__repr__` for readable output

### `BaseModel` (Abstract)
Abstract base for all models. Defines the interface:
- `train(data)` — must be implemented by subclasses
- `evaluate(data)` — must be implemented by subclasses
- Tracks total model count via `model_count` class attribute

### `LinearRegressionModel(BaseModel)`
Simulates training and evaluation of a linear regression model. Reports MSE on evaluation.

### `NeuralNetworkModel(BaseModel)`
Simulates training and evaluation of a neural network. Accepts a `layers` list and reports accuracy on evaluation.

### `DataLoader`
Wraps a dataset and exposes it via `get_data()`.

### `Trainer`
Orchestrates the training pipeline. Accepts any `BaseModel` and a `DataLoader`, then calls `train` and `evaluate`.

## Usage

```python
from main import LinearRegressionModel, NeuralNetworkModel, DataLoader, Trainer, BaseModel

# Create models
lr_model = LinearRegressionModel()
nn_model = NeuralNetworkModel([64, 32, 1])

# Print configs
print(lr_model.config)   # [Config] LinearRegression | lr=0.01 | epochs=10
print(nn_model.config)   # [Config] NeuralNetwork | lr=0.001 | epochs=20

print(f"Models created: {BaseModel.model_count}")

# Run training
loader = DataLoader([1, 2, 3, 4, 5])

Trainer(lr_model, loader).run()
Trainer(nn_model, loader).run()
```

## Sample Output

```
[Config] LinearRegression | lr=0.01 | epochs=10
[Config] NeuralNetwork | lr=0.001 | epochs=20

Models created: 2

--- Training LinearRegression ---
LinearRegression: Training on 5 samples for 10 epochs (lr=0.01)
LinearRegression: Evaluation MSE = 0.042

--- Training NeuralNetwork ---
NeuralNetwork [64, 32, 1]: Training on 5 samples for 20 epochs (lr=0.001)
NeuralNetwork: Evaluation Accuracy = 91.5%
```

## Requirements

- Python 3.7+
- No external dependencies

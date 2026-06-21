"""Train all models in sequence."""

from training.train_diabetes import train as train_diabetes
from training.train_general import train as train_general
from training.train_heart import train as train_heart
from training.train_kidney import train as train_kidney


def main():
    print("Training general disease model...")
    train_general()
    print("Training heart model...")
    train_heart()
    print("Training kidney model...")
    train_kidney()
    print("Training diabetes model...")
    train_diabetes()
    print("All models trained successfully.")


if __name__ == "__main__":
    main()

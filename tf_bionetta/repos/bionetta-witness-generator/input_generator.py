import json
import random


def generate_integer():
    """Generate a random ordinary integer (for example, between 0 and 1000)."""
    return str(random.randint(0, 1 << 15))


def generate_image():
    """Generate a 3x32x32 array of ordinary integers."""
    return [[[generate_integer() for _ in range(28)] for _ in range(28)] for _ in range(1)]


def create_data():
    data = {
        "image": generate_image(),
        "address": generate_integer(),
        "threshold": generate_integer(),
        "nonce": generate_integer(),
        "features": [generate_integer() for _ in range(10)]
    }
    return data


def save_to_json(data, filename):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    filename = "input_sequential.json"
    data = create_data()
    save_to_json(data, filename)
    print(f"Data saved to {filename}")
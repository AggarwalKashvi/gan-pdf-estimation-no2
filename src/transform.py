import numpy as np
import pandas as pd

def compute_parameters(r):
    a_r = 0.5 * (r % 7)
    b_r = 0.3 * ((r % 5) + 1)
    return a_r, b_r

def transform_x_to_z(x, a_r, b_r):
    return x + a_r * np.sin(b_r * x)

def load_and_transform(csv_path, roll_number):
    df = pd.read_csv(csv_path)

    x = df["NO2"].dropna().values

    a_r, b_r = compute_parameters(roll_number)
    z = transform_x_to_z(x, a_r, b_r)

    return z, a_r, b_r
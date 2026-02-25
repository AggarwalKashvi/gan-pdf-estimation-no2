from src.transform import load_and_transform
from src.train import train_gan
from src.pdf_estimation import plot_pdf

ROLL_NUMBER = 102303564

z, a_r, b_r = load_and_transform("data/air_quality.csv", ROLL_NUMBER)

print("a_r =", a_r)
print("b_r =", b_r)

generator = train_gan(z)
plot_pdf(generator)
from math import exp, expm1

from Lab1.task2 import sweep
from Lab4.common import STEP, grid, report, rk4_step

INTERVAL = (0.0, 1.0)
LEFT = 1.0
RIGHT = 1.0


def f(
        x: float,
        y: float,
        z: float
) -> float:
    e = exp(x)
    return (2 * z + e * y) / (e + 1)


def exact(
        x: float
) -> float:
    return expm1(x)


def trajectory(
        a: float,
        b: float,
        h: float,
        y0: float
) -> tuple[list[float], list[float], list[float]]:

    x_values = grid(a, b, h)
    y_values, z_values = [y0], [LEFT]
    for x in x_values[:-1]:
        y, z = rk4_step(f, x, y_values[-1], z_values[-1], h)
        y_values.append(y)
        z_values.append(z)

    return x_values, y_values, z_values


def shooting(
        a: float,
        b: float,
        h: float
) -> tuple[list[float], list[float], list[float]]:
    _, y_zero, z_zero = trajectory(a, b, h, 0.0)
    _, y_one, z_one = trajectory(a, b, h, 1.0)
    residual_zero = z_zero[-1] - y_zero[-1] - RIGHT
    residual_one = z_one[-1] - y_one[-1] - RIGHT
    y0 = 1 - residual_one / (residual_one - residual_zero)

    return trajectory(a, b, h, y0)


def finite_difference(
        a: float,
        b: float,
        h: float
) -> tuple[list[float], list[float]]:
    x_values = grid(a, b, h)
    n = len(x_values) - 1

    lower = [0.0] * n
    diagonal = [0.0] * (n + 1)
    upper = [0.0] * n
    right = [0.0] * (n + 1)
    for i in range(1, n):
        e = exp(x_values[i])
        lower[i - 1] = 1 + h / (e + 1)
        diagonal[i] = -2 - h ** 2 * e / (e + 1)
        upper[i] = 1 - h / (e + 1)

    # Убираем y[2] и y[n - 2] из граничных строк, используя соседние строки.
    diagonal[0] = -3 + lower[0] / upper[1]
    upper[0] = 4 + diagonal[1] / upper[1]
    right[0] = 2 * h * LEFT
    lower[-1] = -4 - diagonal[n - 1] / lower[n - 2]
    diagonal[-1] = 3 - 2 * h - upper[n - 1] / lower[n - 2]
    right[-1] = 2 * h * RIGHT

    _, _, y_values = sweep(lower, diagonal, upper, right)
    return x_values, y_values


def main() -> None:
    a, b = INTERVAL
    h = STEP

    print("4.2. Вариант 14. (exp(x) + 1)y'' − 2y' − exp(x)y = 0")
    print(f"y'({a:g}) = {LEFT:g}, y'({b:g}) − y({b:g}) = {RIGHT:g}, x ∈ [{a:g}, {b:g}]")
    print("Точное решение: exp(x) − 1")
    print(f"h = {h:g}, h/2 = {h / 2:g}")
    x_values, y_values, z_values = shooting(a, b, h)
    _, fine_y, fine_z = shooting(a, b, h / 2)
    report("Метод стрельбы (Рунге–Кутта 4-го порядка и метод секущих)",
           x_values, y_values, fine_y, exact, 4)
    for step, y, z in ((h, y_values, z_values), (h / 2, fine_y, fine_z)):
        left = abs(z[0] - LEFT)
        right = abs(z[-1] - y[-1] - RIGHT)
        print(f"Невязки граничных условий при h = {step:g}: слева {left:.6e}, справа {right:.6e}")

    x_values, y_values = finite_difference(a, b, h)
    _, fine_y = finite_difference(a, b, h / 2)
    report("Конечно-разностный метод", x_values, y_values, fine_y, exact, 2)
    for step, y in ((h, y_values), (h / 2, fine_y)):
        left = (-3 * y[0] + 4 * y[1] - y[2]) / (2 * step) - LEFT
        right = (3 * y[-1] - 4 * y[-2] + y[-3]) / (2 * step) - y[-1] - RIGHT
        print(f"Невязки граничных условий при h = {step:g}: слева {abs(left):.6e}, справа {abs(right):.6e}")


if __name__ == '__main__':
    main()

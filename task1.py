from math import cos, sin

from Lab4.common import STEP, Parser, grid, report, rk4_step, step

INTERVAL = (1.0, 2.0)
INITIAL = (1.0, 1.0)


def f(
        x: float,
        y: float,
        z: float
) -> float:
    return -2 * z * cos(x) / sin(x) - 3 * y


def exact(
        x: float
) -> float:
    # При замене u = y sin(x) получаем u'' + 4u = 0.
    a = INTERVAL[0]
    y0, z0 = INITIAL
    u0 = y0 * sin(a)
    v0 = z0 * sin(a) + y0 * cos(a)
    angle = 2 * (x - a)
    return (u0 * cos(angle) + v0 / 2 * sin(angle)) / sin(x)


def euler(
        a: float,
        b: float,
        h: float,
        y0: float,
        z0: float
) -> tuple[list[float], list[float], list[float]]:

    x_values = grid(a, b, h)
    y_values, z_values = [y0], [z0]
    for x in x_values[:-1]:
        y, z = y_values[-1], z_values[-1]
        y_values.append(y + h * z)
        z_values.append(z + h * f(x, y, z))

    return x_values, y_values, z_values


def runge_kutta(
        a: float,
        b: float,
        h: float,
        y0: float,
        z0: float
) -> tuple[list[float], list[float], list[float]]:

    x_values = grid(a, b, h)
    y_values, z_values = [y0], [z0]
    for x in x_values[:-1]:
        y, z = rk4_step(f, x, y_values[-1], z_values[-1], h)
        y_values.append(y)
        z_values.append(z)

    return x_values, y_values, z_values


def adams(
        a: float,
        b: float,
        h: float,
        y0: float,
        z0: float
) -> tuple[list[float], list[float], list[float]]:

    x_values = grid(a, b, h)
    y_values, z_values = [y0], [z0]
    for x in x_values[:3]:
        y, z = rk4_step(f, x, y_values[-1], z_values[-1], h)
        y_values.append(y)
        z_values.append(z)

    coefficients = [55, -59, 37, -9]
    for i in range(3, len(x_values) - 1):
        y = y_values[i] + h / 24 * sum(
            c * z_values[i - j] for j, c in enumerate(coefficients)
        )
        z = z_values[i] + h / 24 * sum(
            c * f(x_values[i - j], y_values[i - j], z_values[i - j])
            for j, c in enumerate(coefficients)
        )
        y_values.append(y)
        z_values.append(z)

    return x_values, y_values, z_values


def main() -> None:
    parser = Parser('4.1. Решение задачи Коши')
    parser.add_argument('--step', default=str(STEP), metavar='h', help=f'Шаг сетки (по умолчанию {STEP:g})')
    h = step(parser, parser.parse_args().step)
    a, b = INTERVAL
    y0, z0 = INITIAL

    print("4.1. Вариант 14. y'' + 2 ctg(x) y' + 3y = 0")
    print(f"y({a:g}) = {y0:g}, y'({a:g}) = {z0:g}, x ∈ [{a:g}, {b:g}]")
    print("Точное решение: [sin(1) cos(2(x−1)) + (sin(1) + cos(1))/2 · sin(2(x−1))] / sin(x)")
    print(f"h = {h:g}, h/2 = {h / 2:g}")
    for name, method, p in (
            ("Метод Эйлера", euler, 1),
            ("Метод Рунге–Кутты 4-го порядка", runge_kutta, 4),
            ("Метод Адамса 4-го порядка", adams, 4)
    ):
        x_values, y_values, _ = method(a, b, h, y0, z0)
        _, fine_y, _ = method(a, b, h / 2, y0, z0)
        report(name, x_values, y_values, fine_y, exact, p)


if __name__ == '__main__':
    main()

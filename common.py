from argparse import ArgumentParser
from collections.abc import Callable
from math import isclose, isfinite
from sys import stderr

STEP = 0.1


class Parser(ArgumentParser):
    def __init__(self, description: str) -> None:
        super().__init__(description=description, add_help=False)
        self.add_argument('-h', '--help', action='help', help='Показать справку')

    def format_usage(self) -> str:
        return super().format_usage().replace('usage: ', 'Использование: ', 1)

    def format_help(self) -> str:
        return (super().format_help()
                .replace('usage: ', 'Использование: ', 1)
                .replace('\noptions:\n', '\nПараметры:\n', 1))

    def error(self, message: str) -> None:
        self.print_usage(stderr)
        self.exit(2, 'Некорректные аргументы. Используйте --help для справки.\n')


def step(parser: Parser, text: str) -> float:
    try:
        h = float(text)
    except ValueError:
        h = 0
    if 0 < h <= 0.25:
        intervals = 1 / h
        if isfinite(intervals) and isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-9):
            return h
    parser.exit(2, 'Шаг h должен делить отрезок длины 1 на целое число частей (не менее четырёх).\n')


def grid(
        a: float,
        b: float,
        h: float
) -> list[float]:
    n = round((b - a) / h)
    return [a + i * h for i in range(n)] + [b]


def rk4_step(
        f: Callable[[float, float, float], float],
        x: float,
        y: float,
        z: float,
        h: float
) -> tuple[float, float]:
    k1, l1 = h * z, h * f(x, y, z)
    k2 = h * (z + l1 / 2)
    l2 = h * f(x + h / 2, y + k1 / 2, z + l1 / 2)
    k3 = h * (z + l2 / 2)
    l3 = h * f(x + h / 2, y + k2 / 2, z + l2 / 2)
    k4 = h * (z + l3)
    l4 = h * f(x + h, y + k3, z + l3)

    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6, z + (l1 + 2 * l2 + 2 * l3 + l4) / 6


def report(
        name: str,
        x_values: list[float],
        y_values: list[float],
        fine_values: list[float],
        exact: Callable[[float], float],
        p: int
) -> None:
    print(f"\n{name}, p = {p}")
    print(f"{'x':>6}  {'y_h':>11}  {'y_(h/2)':>11}  {'y точное':>11}"
          f"  {'Ошибка h':>11}  {'Ошибка h/2':>11}  {'Р–Р h/2':>11}")
    estimates = []
    for i, (x, y) in enumerate(zip(x_values, y_values)):
        fine = fine_values[2 * i]
        reference = exact(x)
        estimate = abs(fine - y) / (2 ** p - 1)
        estimates.append(estimate)
        print(
            f"{x:6.3f}  {y:11.8f}  {fine:11.8f}  {reference:11.8f}"
            f"  {abs(y - reference):11.3e}  {abs(fine - reference):11.3e}"
            f"  {estimate:11.3e}"
        )

    coarse_error = max(abs(y - exact(x)) for x, y in zip(x_values, y_values))
    fine_h = (x_values[-1] - x_values[0]) / (len(fine_values) - 1)
    fine_error = max(
        abs(y - exact(x_values[0] + i * fine_h))
        for i, y in enumerate(fine_values)
    )
    print(f"Максимальная абсолютная погрешность при h: {coarse_error:.6e}")
    print(f"Максимальная абсолютная погрешность при h/2: {fine_error:.6e}")
    print(f"Максимальная оценка Рунге–Ромберга для h/2 на общих узлах: {max(estimates):.6e}")

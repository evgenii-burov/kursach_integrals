"""Символьные локальные величины МКЭ для радиальной задачи в цилиндре.

Установка SymPy: python -m pip install sympy
Запуск: python матрица_масс.py

Принятые аппроксимации соответствуют теоретической части проекта:
lambda и gamma линейны на элементе, f интерполируется выбранным базисом.
"""

from math import lcm

import sympy as sp


def lagrange_basis(nodes, xi):
    """Построить полиномы Лагранжа по заданным узлам."""
    basis = []
    for i, node_i in enumerate(nodes):
        phi_i = sp.prod(
            (xi - node_j) / (node_i - node_j)
            for j, node_j in enumerate(nodes)
            if j != i
        )
        basis.append(sp.expand(phi_i))
    return basis


def integrate_expression(expression, xi):
    """Точно проинтегрировать выражение по шаблонному элементу [0, 1]."""
    return sp.factor(sp.integrate(expression, (xi, 0, 1)))


def reference_matrices(phi, xi):
    """Вычислить D_s и C_s по формуле (52) при s = 0, 1, 2."""
    values = sp.Matrix(phi)
    derivatives = values.diff(xi)
    D, C = [], []
    for s in range(3):
        weight = xi**s
        D.append((weight * derivatives * derivatives.T).applyfunc(
            lambda entry: integrate_expression(entry, xi)
        ))
        C.append((weight * values * values.T).applyfunc(
            lambda entry: integrate_expression(entry, xi)
        ))
    return D, C


def matrix_tex(matrix):
    """Вынести общий знаменатель за скобки, как в теории."""
    denominator = lcm(*(int(sp.denom(x)) for x in matrix))
    factor = rf"\frac{{1}}{{{denominator}}}" if denominator != 1 else ""
    return factor + sp.latex(denominator * matrix)


def make_element_quantity(choice, phi, xi, R, h, lam, gamma, f_values):
    """Построить G, M или b для выбранного базиса."""
    derivatives = [sp.diff(function, xi) for function in phi]
    count = len(phi)

    if choice == "1":  # Диффузионная матрица жёсткости G
        return sp.Matrix(count, count, lambda i, j: sp.factor(
            integrate_expression(
                lam * (R + h * xi) * derivatives[i] * derivatives[j] / h,
                xi,
            )
        ))

    if choice == "2":  # Матрица реакции (массы) M
        return sp.Matrix(count, count, lambda i, j: sp.factor(
            h * integrate_expression(
                (R + h * xi) * gamma * phi[i] * phi[j], xi
            )
        ))

    if choice == "3":  # Вектор нагрузки b
        f_interpolant = sum(
            f_values[i] * phi[i] for i in range(count)
        )
        return sp.Matrix(count, 1, lambda i, _j: sp.factor(
            h * integrate_expression(
                (R + h * xi) * f_interpolant * phi[i], xi
            )
        ))

    raise ValueError("Неизвестный тип локальной величины")


def main():
    xi = sp.symbols("xi")
    R, h = sp.symbols("R h", positive=True)
    lambda_1, lambda_2 = sp.symbols("lambda_1 lambda_2")
    gamma_1, gamma_2 = sp.symbols("gamma_1 gamma_2")
    lambda_expr = lambda_1 * (1 - xi) + lambda_2 * xi
    gamma_expr = gamma_1 * (1 - xi) + gamma_2 * xi

    basis_settings = (
        ("Линейный", [sp.Rational(0), sp.Rational(1)]),
        ("Кубический", [
            sp.Rational(0), sp.Rational(1, 3),
            sp.Rational(2, 3), sp.Rational(1),
        ]),
    )
    quantities = (
        ("1", "Матрица жёсткости G"),
        ("2", "Матрица масс M"),
        ("3", "Вектор правой части b"),
    )
    tex_lines = [
        r"\documentclass[12pt]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T2A]{fontenc}",
        r"\usepackage[russian]{babel}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage[a4paper,margin=2cm]{geometry}",
        r"\renewcommand{\arraystretch}{1.5}",
        r"\setlength{\jot}{8pt}",
        r"\begin{document}",
        r"\section*{Локальные матрицы и векторы конечных элементов}",
        r"Параметры $R$, $h$, $\lambda_1$, $\lambda_2$, $\gamma_1$, $\gamma_2$ и узловые значения $f_i$ являются символическими.",
    ]

    for basis_folder, nodes in basis_settings:
        phi = lagrange_basis(nodes, xi)
        f_values = sp.symbols(f"f_1:{len(phi) + 1}")
        tex_lines.append(rf"\section*{{{basis_folder} базис}}")
        tex_lines.append(r"Базисные функции:")
        basis_formula = r"\begin{aligned}" + "\n"
        basis_formula += r"\\".join(
            rf"\varphi_{{{i + 1}}}(\xi) &= {sp.latex(function)}"
            for i, function in enumerate(phi)
        )
        basis_formula += r"\end{aligned}"
        tex_lines.extend([r"\[", basis_formula, r"\]"])

        D, C = reference_matrices(phi, xi)
        tex_lines.append(r"\subsection*{Вспомогательные матрицы}")
        for s in range(3):
            tex_lines.append(
                rf"\[D_{s} = {matrix_tex(D[s])},\qquad C_{s} = {matrix_tex(C[s])}.\]"
            )

        for quantity_choice, quantity_folder in quantities:
            quantity = make_element_quantity(
                quantity_choice,
                phi,
                xi,
                R,
                h,
                lambda_expr,
                gamma_expr,
                f_values,
            )
            symbol = {"1": "G", "2": "M", "3": "b"}[quantity_choice]
            tex_lines.append(rf"\subsection*{{{quantity_folder}}}")
            tex_lines.extend([
                r"\[",
                rf"{symbol} = {sp.latex(quantity)}",
                r"\]",
            ])

    tex_lines.append(r"\end{document}")
    output_file = "Результаты_МКЭ.tex"
    with open(output_file, "w", encoding="utf-8") as tex_file:
        tex_file.write("\n".join(tex_lines) + "\n")


if __name__ == "__main__":
    main()

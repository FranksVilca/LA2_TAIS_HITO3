"""Calcula las 21 metricas de KC1 a partir del texto de UNA funcion C/C++ (para la demo).

El codigo solo se analiza como texto, nunca se compila ni se ejecuta. Es una aproximacion a
la herramienta original de NASA (McCabe IQ): las formulas de Halstead coinciden con las del
dataset, pero las reglas de conteo pueden diferir. DESIGN_COMPLEXITY y ESSENTIAL_COMPLEXITY
requieren el grafo de flujo y se estiman (diseno = ciclomatica, esencial = 1).
"""
from __future__ import annotations

import math
import re

ESTIMATED = ["DESIGN_COMPLEXITY", "ESSENTIAL_COMPLEXITY"]

TOKEN = re.compile(r"""
     (?P<comment>//[^\n]*|/\*.*?\*/)
    |(?P<preproc>^[ \t]*\#(?:\\\n|[^\n])*)
    |(?P<literal>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
    |(?P<number>\.?\d(?:[eEpP][+-]|[\w.'])*)
    |(?P<word>[A-Za-z_]\w*)
    |(?P<op><<=|>>=|->\*|\.\.\.|::|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|\S)
    |(?P<newline>\n)
""", re.VERBOSE | re.DOTALL | re.MULTILINE)

# Palabras reservadas que cuentan como operadores; el resto de identificadores son operandos.
KEYWORDS = set("""auto bool break case catch char class const constexpr continue default delete do
double else enum extern float for goto if inline int long namespace new operator private
protected public register return short signed sizeof static struct switch template throw try
typedef typename union unsigned using virtual void volatile while""".split())
DECISIONS = {"if", "for", "while", "case", "catch", "&&", "||", "?"}
CLOSERS = {")", "]", "}"}          # cada par (), [] y {} cuenta como un solo operador
QUALIFIERS = {"const", "override", "final", "noexcept", "volatile"}


def _find_function(tokens):
    """Indices (inicio, fin) de los cuerpos de funcion que no estan dentro de otro."""
    bodies, depth, start = [], 0, None
    for i, (kind, text, _) in enumerate(tokens):
        if text == "{":
            if start is None:
                j = i - 1
                while j >= 0 and tokens[j][1] in QUALIFIERS:
                    j -= 1
                if j >= 0 and tokens[j][1] == ")":
                    start, depth = i, 0
            if start is not None:
                depth += 1
        elif text == "}" and start is not None:
            depth -= 1
            if depth == 0:
                bodies.append((start, i))
                start = None
    return bodies, start is not None


def extract_metrics(code: str) -> dict[str, float]:
    """Devuelve las metricas de KC1; lanza ValueError si no hay exactamente una funcion."""
    code = code.replace("\r\n", "\n").strip("\n")
    every = []                                   # (tipo, texto, linea)
    line = 0
    for m in TOKEN.finditer(code):
        every.append((m.lastgroup, m.group(), line))
        line += m.group().count("\n")

    tokens = [t for t in every if t[0] in ("literal", "number", "word", "op")]
    bodies, unclosed = _find_function(tokens)
    if unclosed:
        raise ValueError("Faltan llaves de cierre: pegue la función completa.")
    if not bodies:
        raise ValueError("No se encontró una función C/C++ (firma seguida de un cuerpo entre llaves).")
    if len(bodies) > 1:
        raise ValueError(f"Hay {len(bodies)} funciones: pegue una sola, como los módulos de KC1.")
    body_start = bodies[0][0]

    # ---- lineas ----
    n_lines = code.count("\n") + 1
    has_code, has_comment = set(), set()
    for i, (kind, text, ln) in enumerate(tokens):
        # la firma y las llaves sueltas no se cuentan como lineas ejecutables
        if i > body_start and text not in ("{", "}", ";"):
            has_code.add(ln)
    for kind, text, ln in every:
        if kind == "comment":
            has_comment.update(range(ln, ln + text.count("\n") + 1))
    all_code = {t[2] for t in tokens}
    blank = sum(1 for s in code.split("\n") if not s.strip())

    # ---- Halstead ----
    operators, operands = [], []
    cc = 1
    for kind, text, _ in tokens:
        if text in DECISIONS:
            cc += 1
        if text in CLOSERS:
            continue
        if kind == "op" or (kind == "word" and text in KEYWORDS):
            operators.append(text)
        else:
            operands.append(text)
    N1, N2 = len(operators), len(operands)
    u1, u2 = len(set(operators)), len(set(operands))
    length = N1 + N2
    volume = length * math.log2(u1 + u2) if u1 + u2 else 0.0
    difficulty = (u1 / 2) * (N2 / u2) if u2 else 0.0
    level = 1 / difficulty if difficulty else 0.0
    effort = difficulty * volume

    values = {
        "LOC_BLANK": blank,
        "BRANCH_COUNT": 2 * cc - 1,
        "LOC_CODE_AND_COMMENT": len(has_comment & all_code),
        "LOC_COMMENTS": len(has_comment - all_code),
        "CYCLOMATIC_COMPLEXITY": cc,
        "DESIGN_COMPLEXITY": cc,
        "ESSENTIAL_COMPLEXITY": 1,
        "LOC_EXECUTABLE": len(has_code),
        "HALSTEAD_CONTENT": level * volume,
        "HALSTEAD_DIFFICULTY": difficulty,
        "HALSTEAD_EFFORT": effort,
        "HALSTEAD_ERROR_EST": volume / 3000,
        "HALSTEAD_LENGTH": length,
        "HALSTEAD_LEVEL": level,
        "HALSTEAD_PROG_TIME": effort / 18,
        "HALSTEAD_VOLUME": volume,
        "NUM_OPERANDS": N2,
        "NUM_OPERATORS": N1,
        "NUM_UNIQUE_OPERANDS": u2,
        "NUM_UNIQUE_OPERATORS": u1,
        "LOC_TOTAL": n_lines,
    }
    return {k: round(float(v), 2) for k, v in values.items()}

"""Expand constant integer loops without changing statement or arithmetic order.

Used by the fused shader generator to give WGSL constant indices into the tiny
per-body matrices. The canonical GLSL equations remain the source of truth.
"""
import ast
import re

LOOP = re.compile(r'for\s*\(\s*(int|uint)\s+(\w+)\s*=\s*([^;]+);\s*\2\s*(<=|>=|<|>)\s*([^;]+);\s*(\+\+\2|\2\+\+|--\2|\2--)\s*\)')


def integer(expression):
    node = ast.parse(re.sub(r'(?<=\d)u\b', '', expression.strip()), mode='eval').body
    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            a, b = visit(n.left), visit(n.right)
            return a + b if isinstance(n.op, ast.Add) else a - b
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -visit(n.operand)
        raise ValueError('Nonconstant integer bound: ' + expression)
    return visit(node)


def statement_end(source, start):
    while source[start].isspace():
        start += 1
    loop = LOOP.match(source, start)
    if loop:
        return statement_end(source, loop.end())
    braces = parentheses = 0
    block = source[start] == '{'
    for i in range(start, len(source)):
        ch = source[i]
        if ch == '{': braces += 1
        elif ch == '}':
            braces -= 1
            if block and braces == 0: return i + 1
        elif ch == '(': parentheses += 1
        elif ch == ')': parentheses -= 1
        elif ch == ';' and braces == 0 and parentheses == 0: return i + 1
    raise ValueError('Unterminated shader statement')


def unroll(source):
    position = 0
    while match := LOOP.search(source, position):
        kind, variable, begin, relation, end, increment = match.groups()
        try:
            begin, end = integer(begin), integer(end)
        except (ValueError, SyntaxError):
            position = match.end()
            continue
        step = 1 if '++' in increment else -1
        compare = {'<': lambda v: v < end, '<=': lambda v: v <= end,
                   '>': lambda v: v > end, '>=': lambda v: v >= end}[relation]
        finish = statement_end(source, match.end())
        body = source[match.end():finish].strip()
        statements = []
        value = begin
        while compare(value):
            if len(statements) >= 64:
                raise ValueError('Unexpected loop bound')
            expanded = re.sub(r'\b' + re.escape(variable) + r'\b', str(value) + ('u' if kind == 'uint' else ''), body)
            statements.append('{\n' + unroll(expanded) + '\n}')
            value += step
        # A for loop is one statement even when controlled by an unbraced if.
        replacement = '{\n' + '\n'.join(statements) + '\n}'
        source = source[:match.start()] + replacement + source[finish:]
        position = match.start() + len(replacement)
    return source

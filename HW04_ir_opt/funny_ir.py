#!/usr/bin/env python3
"""Funny -> three-address IR, CFG, local optimizations and register coloring."""

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from itertools import count

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW3 = os.path.join(ROOT, "HW03_types")
if HW3 not in sys.path:
    sys.path.insert(0, HW3)

from ast_nodes import (ArrayAccess, Assignment, BinaryOp, Block, BoolLiteral,
                       Call, Compare, Function, If, IntLiteral, Module, Name,
                       Quantifier, UnaryOp, While, Assert)
from lexer import LexError, tokenize
from parser import ParseError, Parser
from semantic_analyzer import SemanticAnalyzer

ARITH = {"+": "add", "-": "sub", "*": "mul", "/": "div"}
ALU = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
       "mul": lambda a, b: a * b, "div": lambda a, b: trunc_div(a, b),
       "neg": lambda a: -a}
CMP = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
       "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
       ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
TERMINATORS = {"br", "jmp", "ret", "trap"}
PURE = {"mov", "add", "sub", "mul", "neg", "alen"}
CSE_OPS = {"add", "sub", "mul", "div", "neg", "aload", "alen"}
PASSES = {"const", "alg", "cse", "dce"}


def wrap(value):
    return (value + 2 ** 31) % 2 ** 32 - 2 ** 31


def trunc_div(left, right):
    if right == 0:
        raise ZeroDivisionError
    result = abs(left) // abs(right)
    return result if (left < 0) == (right < 0) else -result


def is_tmp(value):
    return isinstance(value, str) and value.startswith("%")


@dataclass
class Instr:
    op: str
    dst: object = None
    args: list = field(default_factory=list)
    aux: object = None

    def defs(self):
        if self.dst is None:
            return []
        return self.dst if isinstance(self.dst, list) else [self.dst]

    def uses(self):
        return [arg for arg in self.args if isinstance(arg, str)]

    def __str__(self):
        args = " ".join(map(str, self.args))
        if self.op == "label":
            return f"{self.aux}:"
        if self.op == "jmp":
            return f"  jmp {self.aux}"
        if self.op == "br":
            return f"  br {self.aux[0]} {args} {self.aux[1]} {self.aux[2]}"
        if self.op == "ret":
            return f"  ret {', '.join(self.args)}".rstrip()
        if self.op == "trap":
            return "  trap"
        if self.op == "call":
            return f"  {', '.join(self.dst)} = call {self.aux} {args}".rstrip()
        return f"  {self.dst} = {self.op} {args}"


@dataclass
class IRFunction:
    name: str
    params: list
    returns: list
    locals: list
    types: dict
    code: list


class Generator:
    def __init__(self, function):
        self.code, self.temp_number, self.label_number = [], 0, 0
        declarations = function.params + function.returns + function.uses
        self.types = {item.name: item.type for item in declarations}

    def emit(self, op, dst=None, args=(), aux=None):
        self.code.append(Instr(op, dst, list(args), aux))

    def temp(self, type_name="int"):
        self.temp_number += 1
        name = f"%t{self.temp_number}"
        self.types[name] = type_name
        return name

    def label(self):
        self.label_number += 1
        return f"L{self.label_number}"

    def place(self, label):
        self.emit("label", aux=label)

    def expr(self, node, dst=None):
        if isinstance(node, (IntLiteral, BoolLiteral, Name)):
            value = node.value if isinstance(node, (IntLiteral, BoolLiteral)) else node.name
            if dst is not None:
                self.emit("mov", dst, [value])
                return dst
            return value
        target = dst or self.temp(getattr(node, "type", "int") or "int")
        if isinstance(node, UnaryOp) and node.op == "-":
            self.emit("neg", target, [self.expr(node.operand)])
        elif isinstance(node, UnaryOp) and node.op == "not":
            self.emit("not", target, [self.expr(node.operand)])
        elif isinstance(node, BinaryOp) and node.op in ARITH:
            self.emit(ARITH[node.op], target, [self.expr(node.left), self.expr(node.right)])
        elif isinstance(node, BinaryOp) and node.op in ("and", "or", "->"):
            self.emit("logic_" + node.op.replace("->", "implies"), target,
                      [self.expr(node.left), self.expr(node.right)])
        elif isinstance(node, ArrayAccess):
            self.emit("aload", target, [self.expr(node.array), self.expr(node.index)])
        elif isinstance(node, Call):
            if node.name == "length":
                self.emit("alen", target, [self.expr(node.args[0])])
            else:
                self.emit("call", [target], [self.expr(arg) for arg in node.args], node.name)
        else:
            raise ValueError(f"unsupported expression: {type(node).__name__}")
        return target

    def condition(self, node, true_label, false_label):
        if isinstance(node, Compare):
            self.emit("br", None, [self.expr(node.left), self.expr(node.right)],
                      (node.op, true_label, false_label))
        elif isinstance(node, BoolLiteral):
            self.emit("jmp", aux=true_label if node.value else false_label)
        elif isinstance(node, UnaryOp) and node.op == "not":
            self.condition(node.operand, false_label, true_label)
        elif isinstance(node, BinaryOp) and node.op in ("and", "or", "->"):
            middle = self.label()
            if node.op == "and":
                self.condition(node.left, middle, false_label)
                self.place(middle)
                self.condition(node.right, true_label, false_label)
            elif node.op == "or":
                self.condition(node.left, true_label, middle)
                self.place(middle)
                self.condition(node.right, true_label, false_label)
            else:
                self.condition(node.left, middle, true_label)
                self.place(middle)
                self.condition(node.right, true_label, false_label)
        else:
            self.emit("br", None, [self.expr(node), True, False],
                      ("!=", true_label, false_label))

    def statement(self, node):
        if isinstance(node, Block):
            for statement in node.statements:
                self.statement(statement)
        elif isinstance(node, Assignment):
            if isinstance(node.targets[0], ArrayAccess):
                target = node.targets[0]
                self.emit("aupd", target.array.name, [self.expr(target.array),
                          self.expr(target.index), self.expr(node.value)])
            elif len(node.targets) == 1:
                self.expr(node.value, node.targets[0].name)
            else:
                call = node.value
                self.emit("call", [target.name for target in node.targets],
                          [self.expr(arg) for arg in call.args], call.name)
        elif isinstance(node, If):
            true_label, end_label = self.label(), self.label()
            false_label = self.label() if node.else_branch else end_label
            self.condition(node.condition, true_label, false_label)
            self.place(true_label)
            self.statement(node.then_branch)
            if node.else_branch:
                self.emit("jmp", aux=end_label)
                self.place(false_label)
                self.statement(node.else_branch)
            self.place(end_label)
        elif isinstance(node, While):
            condition, body, end = self.label(), self.label(), self.label()
            self.place(condition)
            self.condition(node.condition, body, end)
            self.place(body)
            self.statement(node.body)
            self.emit("jmp", aux=condition)
            self.place(end)
        elif isinstance(node, Assert) and node.kind == "assert":
            good, bad = self.label(), self.label()
            self.condition(node.condition, good, bad)
            self.place(bad)
            self.emit("trap")
            self.place(good)


def generate(function):
    generator = Generator(function)
    generator.place("entry")
    generator.statement(function.body)
    generator.emit("ret", args=[item.name for item in function.returns])
    pairs = lambda values: [(item.name, item.type) for item in values]
    return IRFunction(function.name, pairs(function.params), pairs(function.returns),
                      pairs(function.uses), generator.types, generator.code)


@dataclass
class BasicBlock:
    label: str
    instrs: list

    @property
    def successors(self):
        if not self.instrs:
            return []
        last = self.instrs[-1]
        if last.op == "jmp":
            return [last.aux]
        if last.op == "br":
            return [last.aux[1], last.aux[2]]
        return []


def build_cfg(code):
    blocks, block_number = [], 0
    terminated = lambda block: bool(block.instrs) and block.instrs[-1].op in TERMINATORS
    for instruction in code:
        if instruction.op == "label":
            if blocks and not terminated(blocks[-1]):
                blocks[-1].instrs.append(Instr("jmp", aux=instruction.aux))
            blocks.append(BasicBlock(instruction.aux, []))
        else:
            if not blocks:
                blocks.append(BasicBlock("entry", []))
            if terminated(blocks[-1]):
                block_number += 1
                blocks.append(BasicBlock(f"dead{block_number}", []))
            blocks[-1].instrs.append(instruction)
    return blocks


def reachable(blocks):
    by_label = {block.label: block for block in blocks}
    seen, pending = set(), [blocks[0].label] if blocks else []
    while pending:
        label = pending.pop()
        if label not in seen and label in by_label:
            seen.add(label)
            pending.extend(by_label[label].successors)
    return [block for block in blocks if block.label in seen]


def flatten(blocks):
    referenced = set()
    for block in blocks:
        for instruction in block.instrs:
            if instruction.op == "jmp":
                referenced.add(instruction.aux)
            elif instruction.op == "br":
                referenced.update(instruction.aux[1:])
    result = []
    for index, block in enumerate(blocks):
        instructions = list(block.instrs)
        if (instructions and instructions[-1].op == "jmp" and index + 1 < len(blocks)
                and instructions[-1].aux == blocks[index + 1].label):
            instructions.pop()
        if index == 0 or block.label in referenced:
            result.append(Instr("label", aux=block.label))
        result.extend(instructions)
    return result


def liveness(blocks):
    use, defined = {}, {}
    for block in blocks:
        used, defs = set(), set()
        for instruction in block.instrs:
            used |= {name for name in instruction.uses() if name not in defs}
            defs |= set(instruction.defs())
        use[block.label], defined[block.label] = used, defs
    live_in = {block.label: set() for block in blocks}
    live_out = {block.label: set() for block in blocks}
    changed = True
    while changed:
        changed = False
        for block in reversed(blocks):
            out = set().union(*(live_in[label] for label in block.successors))
            new_in = use[block.label] | (out - defined[block.label])
            if out != live_out[block.label] or new_in != live_in[block.label]:
                live_out[block.label], live_in[block.label] = out, new_in
                changed = True
    return live_in, live_out


def interference(blocks):
    _, live_out = liveness(blocks)
    graph = defaultdict(set)
    for block in blocks:
        live = set(live_out[block.label])
        for instruction in reversed(block.instrs):
            defs = instruction.defs()
            for defined in defs:
                if is_tmp(defined):
                    graph[defined]
                    for other in live | set(defs):
                        if is_tmp(other) and other != defined:
                            graph[defined].add(other)
                            graph[other].add(defined)
            live -= set(defs)
            live |= set(instruction.uses())
    return graph


def color(graph):
    colors = {}
    for name in sorted(graph, key=lambda item: (-len(graph[item]), item)):
        used = {colors[other] for other in graph[name] if other in colors}
        colors[name] = next(i for i in count() if i not in used)
    return colors


def pass_const(block):
    environment = {}
    for instruction in block.instrs:
        if instruction.op not in ("ret", "call", "aupd"):
            instruction.args = [environment.get(arg, arg) if isinstance(arg, str) else arg
                                for arg in instruction.args]
        operation = instruction.op
        if operation in ALU and all(isinstance(arg, int) for arg in instruction.args):
            if operation != "div" or instruction.args[1] != 0:
                instruction.op = "mov"
                instruction.args = [wrap(ALU[operation](*instruction.args))]
        elif instruction.op == "br" and all(isinstance(arg, int) for arg in instruction.args):
            comparison, true, false = instruction.aux
            instruction.op, instruction.aux, instruction.args = "jmp", (
                true if CMP[comparison](*instruction.args) else false), []
        for defined in instruction.defs():
            environment.pop(defined, None)
            for key in [key for key, value in environment.items() if value == defined]:
                del environment[key]
        if instruction.op == "mov" and instruction.dst != instruction.args[0]:
            environment[instruction.dst] = instruction.args[0]


def pass_algebra(block):
    for instruction in block.instrs:
        if instruction.op not in {"add", "sub", "mul", "div"}:
            continue
        x, y = instruction.args
        replacement = None
        if instruction.op in ("add", "sub") and y == 0:
            replacement = x
        elif instruction.op == "add" and x == 0:
            replacement = y
        elif instruction.op in ("mul", "div") and y == 1:
            replacement = x
        elif instruction.op == "mul" and x == 1:
            replacement = y
        elif instruction.op == "mul" and 0 in (x, y):
            replacement = 0
        elif instruction.op == "sub" and x == y:
            replacement = 0
        if replacement is not None:
            instruction.op, instruction.args = "mov", [replacement]
        elif instruction.op == "mul" and 2 in (x, y):
            other = y if x == 2 else x
            instruction.op, instruction.args = "add", [other, other]


def pass_cse(block):
    available = {}
    for instruction in block.instrs:
        key = None
        if instruction.op in CSE_OPS:
            args = sorted(instruction.args, key=str) if instruction.op in ("add", "mul") else instruction.args
            key = (instruction.op, tuple(args))
            if key in available:
                instruction.op, instruction.args, key = "mov", [available[key]], None
        for defined in instruction.defs():
            available = {candidate: value for candidate, value in available.items()
                         if value != defined and defined not in candidate[1]}
        if key and instruction.dst not in key[1]:
            available[key] = instruction.dst


def pass_dce(blocks):
    _, live_out = liveness(blocks)
    for block in blocks:
        live, kept = set(live_out[block.label]), []
        for instruction in reversed(block.instrs):
            defs = instruction.defs()
            pure = instruction.op in PURE or (
                instruction.op == "div" and len(instruction.args) == 2
                and isinstance(instruction.args[1], int) and instruction.args[1] != 0)
            if (pure and not set(defs) & live) or (
                    instruction.op == "mov" and instruction.dst == instruction.args[0]):
                continue
            kept.append(instruction)
            live = (live - set(defs)) | set(instruction.uses())
        block.instrs = list(reversed(kept))


def optimize(blocks, passes):
    for _ in range(30):
        before = [(block.label, [str(item) for item in block.instrs]) for block in blocks]
        for block in blocks:
            if "const" in passes:
                pass_const(block)
            if "alg" in passes:
                pass_algebra(block)
            if "cse" in passes:
                pass_cse(block)
        if "dce" in passes:
            pass_dce(blocks)
        blocks = reachable(blocks)
        after = [(block.label, [str(item) for item in block.instrs]) for block in blocks]
        if before == after:
            break
    return blocks


def metrics(blocks):
    graph = interference(blocks)
    colors = color(graph)
    temporaries = {name for block in blocks for item in block.instrs
                   for name in item.defs() + item.uses() if is_tmp(name)}
    return {"instrs": sum(item.op != "label" for item in flatten(blocks)),
            "blocks": len(blocks), "temps": len(temporaries),
            "colors": len(set(colors.values()))}, graph, colors


def check_source(text):
    try:
        parser = Parser(tokenize(text))
        tree = parser.parse()
    except (LexError, ParseError) as error:
        return None, [str(error)]
    if parser.errors:
        return None, [str(error) for error in parser.errors]
    analyzer = IRSemanticAnalyzer()
    errors = analyzer.analyze(tree)
    return (tree, []) if not errors else (None, errors)


class IRSemanticAnalyzer(SemanticAnalyzer):
    """Adds the built-in array length operation used by the IR generator."""

    def visit_call(self, node):
        if node.name != "length":
            return super().visit_call(node)
        if len(node.args) != 1:
            self._error(node, "функция 'length' ожидает 1 аргумент")
            node.type = "error"
            return "error"
        argument_type = self.visit(node.args[0])
        if argument_type != "int[]":
            self._error(node, f"length требует int[], получено {argument_type}")
            node.type = "error"
            return "error"
        node.type = "int"
        return "int"


def compile_text(text, passes):
    tree, errors = check_source(text)
    if errors:
        return None, errors
    result = []
    for declaration in tree.declarations:
        if isinstance(declaration, Function):
            function = generate(declaration)
            before = build_cfg(function.code)
            after = optimize(copy.deepcopy(before), passes)
            m0, _, _ = metrics(before)
            m1, graph, colors = metrics(after)
            result.append({"name": declaration.name,
                           "ir0": replace(function, code=flatten(before)),
                           "ir1": replace(function, code=flatten(after)),
                           "bb0": before, "bb1": after, "m0": m0, "m1": m1,
                           "graph": graph, "colors": colors})
    return result, []


def execute_ir(function, arguments=None, functions=None):
    """Execute a generated IR function for optimization-equivalence checks."""
    arguments = arguments or {}
    functions = functions or {}
    values = {name: arguments[name] for name, _ in function.params if name in arguments}
    missing = [name for name, _ in function.params if name not in values]
    if missing:
        raise ValueError(f"missing arguments: {', '.join(missing)}")
    instructions = function.code
    labels = {item.aux: index for index, item in enumerate(instructions)
              if item.op == "label"}

    def value(operand):
        return values[operand] if isinstance(operand, str) else operand

    def assign(destination, result):
        destinations = destination if isinstance(destination, list) else [destination]
        results = result if isinstance(result, (list, tuple)) else [result]
        if len(destinations) != len(results):
            raise RuntimeError("IR result count does not match destinations")
        values.update(zip(destinations, results))

    pc, steps = 0, 0
    while pc < len(instructions):
        steps += 1
        if steps > 100000:
            raise RuntimeError("IR execution exceeded 100000 steps")
        instruction = instructions[pc]
        op = instruction.op
        args = [value(item) for item in instruction.args]
        if op == "label":
            pc += 1
        elif op == "mov":
            assign(instruction.dst, args[0])
            pc += 1
        elif op in ("add", "sub", "mul", "div"):
            assign(instruction.dst, wrap(ALU[op](*args)))
            pc += 1
        elif op == "neg":
            assign(instruction.dst, wrap(-args[0]))
            pc += 1
        elif op == "not":
            assign(instruction.dst, not args[0])
            pc += 1
        elif op.startswith("logic_"):
            logic = op[6:]
            if logic == "implies":
                result = (not args[0]) or args[1]
            elif logic == "and":
                result = args[0] and args[1]
            elif logic == "or":
                result = args[0] or args[1]
            else:
                raise RuntimeError(f"unsupported IR operation: {op}")
            assign(instruction.dst, result)
            pc += 1
        elif op == "aload":
            assign(instruction.dst, args[0][args[1]])
            pc += 1
        elif op == "aupd":
            args[0][args[1]] = args[2]
            pc += 1
        elif op == "alen":
            assign(instruction.dst, len(args[0]))
            pc += 1
        elif op == "br":
            comparison, true_label, false_label = instruction.aux
            target = true_label if CMP[comparison](args[0], args[1]) else false_label
            pc = labels[target]
        elif op == "jmp":
            pc = labels[instruction.aux]
        elif op == "call":
            if instruction.aux not in functions:
                raise RuntimeError(f"unknown function: {instruction.aux}")
            called = functions[instruction.aux]
            result = execute_ir(called, dict(zip(
                (name for name, _ in called.params), args)), functions)
            assign(instruction.dst, result)
            pc += 1
        elif op == "ret":
            return tuple(value(item) for item in instruction.args)
        elif op == "trap":
            raise RuntimeError("IR trap reached")
        else:
            raise RuntimeError(f"unsupported IR operation: {op}")
    raise RuntimeError("IR function ended without ret")


def text_report(results, passes):
    output = [f"# optimizations: {','.join(sorted(passes)) or 'none'}"]
    for result in results:
        output += [f"\n== {result['name']} ==", "-- IR before --"]
        output += [str(item) for item in result["ir0"].code]
        output += ["-- IR after --"] + [str(item) for item in result["ir1"].code]
        output += ["-- temporary coloring --",
                   "  " + (", ".join(f"{name}:c{value}" for name, value in
                                      sorted(result["colors"].items())) or "(none)"),
                   "-- metrics (before -> after) --"]
        output += [f"  {key:7} {result['m0'][key]:>4} -> {result['m1'][key]:>4}"
                   for key in result["m0"]]
    return "\n".join(output) + "\n"


def json_report(results, passes):
    functions = {}
    for result in results:
        function = result["ir1"]
        functions[result["name"]] = {
            "params": function.params, "returns": function.returns,
            "locals": function.locals, "types": function.types,
            "before": {"code": [asdict(item) for item in result["ir0"].code],
                       "metrics": result["m0"]},
            "after": {"code": [asdict(item) for item in function.code],
                      "metrics": result["m1"], "coloring": result["colors"],
                      "cfg": {block.label: block.successors for block in result["bb1"]}}}
    return json.dumps({"passes": sorted(passes), "functions": functions},
                      ensure_ascii=False, indent=2)


def dot_cfg(name, blocks):
    lines = [f'digraph "{name}" {{', '  node [shape=box, fontname=monospace];']
    for block in blocks:
        body = "".join(str(item).strip() + "\\l" for item in block.instrs)
        lines.append(f'  "{block.label}" [label="{block.label}:\\l{body}"];')
        lines.extend(f'  "{block.label}" -> "{successor}";'
                     for successor in block.successors)
    return "\n".join(lines + ["}"]) + "\n"


def dot_conflicts(name, graph, colors):
    lines = [f'graph "{name}" {{', '  node [style=filled, colorscheme=set312];']
    for node in sorted(graph):
        lines.append(f'  "{node}" [label="{node}\\nc{colors[node]}", '
                     f'fillcolor={colors[node] % 12 + 1}];')
    lines.extend(f'  "{left}" -- "{right}";'
                 for left in sorted(graph) for right in sorted(graph[left])
                 if left < right)
    return "\n".join(lines + ["}"]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Funny IR and optimizations")
    parser.add_argument("file")
    parser.add_argument("--opt", default="const,alg,dce",
                        help="const,alg,cse,dce, all, or none")
    parser.add_argument("--dot", action="store_true")
    parser.add_argument("--out", help="output directory")
    args = parser.parse_args(argv)
    passes = PASSES if args.opt == "all" else set() if args.opt == "none" else set(args.opt.split(","))
    if passes - PASSES:
        parser.error(f"unknown optimizations: {sorted(passes - PASSES)}")
    with open(args.file, encoding="utf-8") as source_file:
        results, errors = compile_text(source_file.read(), passes)
    if errors:
        print("\n".join(f"{args.file}: {error}" for error in errors), file=sys.stderr)
        return 1
    output_dir = args.out or os.path.dirname(os.path.abspath(args.file))
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, os.path.splitext(os.path.basename(args.file))[0])
    report = text_report(results, passes)
    with open(base + ".ir.txt", "w", encoding="utf-8") as output:
        output.write(report)
    with open(base + ".ir.json", "w", encoding="utf-8") as output:
        output.write(json_report(results, passes) + "\n")
    if args.dot:
        for result in results:
            with open(f"{base}.{result['name']}.cfg.dot", "w", encoding="utf-8") as output:
                output.write(dot_cfg(result["name"], result["bb1"]))
            with open(f"{base}.{result['name']}.conflicts.dot", "w", encoding="utf-8") as output:
                output.write(dot_conflicts(result["name"], result["graph"], result["colors"]))
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

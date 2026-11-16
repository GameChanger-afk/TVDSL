import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from funny_ir import BasicBlock, Instr, color, compile_text, execute_ir, flatten, interference


PROGRAM = """
function calc(a: int)
    returns r: int
{
    uses x: int;
    x = 2 * (a + 0);
    if (a > 0) {
        r = x + 0;
    } else {
        r = x * 1;
    }
}
"""


class IRTests(unittest.TestCase):
    def test_cfg_and_optimizations(self):
        result, errors = compile_text(PROGRAM, {"const", "alg", "dce"})
        self.assertFalse(errors)
        function = result[0]
        self.assertGreaterEqual(function["m0"]["blocks"], 3)
        self.assertLess(function["m1"]["instrs"], function["m0"]["instrs"])
        self.assertIn("calc", function["name"])
        self.assertIsNotNone(function["colors"])

    def test_json_ready_ir(self):
        result, errors = compile_text(PROGRAM, set())
        self.assertFalse(errors)
        code = [item.__dict__ for item in result[0]["ir1"].code]
        json.dumps(code)
        self.assertTrue(any(item["op"] == "br" for item in code))

    def test_invalid_program_is_rejected(self):
        result, errors = compile_text("function f() returns r: int { r = x; }", set())
        self.assertIsNone(result)
        self.assertTrue(errors)

    def test_while_cfg_has_back_edge(self):
        program = """
        function loop(n: int)
            returns r: int
        {
            uses i: int;
            i = 0;
            r = 0;
            while (i < n) {
                r = r + i;
                i = i + 1;
            }
        }
        """
        result, errors = compile_text(program, set())
        self.assertFalse(errors)
        blocks = result[0]["bb0"]
        condition = next(block for block in blocks if len(block.successors) == 2)
        body = next(block for block in blocks if block.label in condition.successors
                    and block.label != condition.successors[1])
        self.assertIn(condition.label, body.successors)
        self.assertEqual(execute_ir(result[0]["ir0"], {"n": 5}), (10,))

    def test_algebraic_optimization_replaces_add_zero(self):
        result, errors = compile_text(PROGRAM, {"alg"})
        self.assertFalse(errors)
        instructions = result[0]["ir1"].code
        self.assertTrue(any(item.op == "mov" and item.args == ["a"]
                            for item in instructions))
        self.assertFalse(any(item.op == "add" and 0 in item.args
                             for item in instructions))

    def test_conflicting_temporaries_get_different_colors(self):
        program = """
        function colors(a: int, b: int)
            returns r: int
        {
            r = (a + 1) * (b + 2);
        }
        """
        result, errors = compile_text(program, set())
        self.assertFalse(errors)
        graph, colors = result[0]["graph"], result[0]["colors"]
        self.assertTrue(graph)
        for name, neighbors in graph.items():
            for neighbor in neighbors:
                self.assertNotEqual(colors[name], colors[neighbor])

    def test_optimization_preserves_execution_result(self):
        result, errors = compile_text(PROGRAM, {"const", "alg", "cse", "dce"})
        self.assertFalse(errors)
        function = result[0]
        for arguments in ({"a": -3, "b": -1}, {"a": 4, "b": 2}):
            before = execute_ir(function["ir0"], arguments)
            after = execute_ir(function["ir1"], arguments)
            self.assertEqual(before, after)

    def test_const_folding_removes_unreachable_branch(self):
        program = """
        function branch()
            returns r: int
        {
            if (1 < 2) {
                r = 10;
            } else {
                r = 20;
            }
        }
        """
        result, errors = compile_text(program, {"const"})
        self.assertFalse(errors)
        labels = {block.label for block in result[0]["bb1"]}
        self.assertEqual(result[0]["m1"]["blocks"], 3)
        self.assertNotIn("L3", labels)
        self.assertEqual(execute_ir(result[0]["ir1"]), (10,))

    def test_isolated_temporary_gets_first_color(self):
        blocks = [BasicBlock("entry", [
            Instr("mov", "%t1", [1]),
            Instr("ret", args=["%t1"]),
        ])]
        graph = interference(blocks)
        self.assertEqual(color(graph), {"%t1": 0})


if __name__ == "__main__":
    unittest.main()

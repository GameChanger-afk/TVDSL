import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from funny_ir import compile_text, flatten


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


if __name__ == "__main__":
    unittest.main()

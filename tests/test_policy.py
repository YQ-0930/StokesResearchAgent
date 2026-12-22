import unittest
from agent.policy import validate_proposal, evaluate_group

class PolicyTests(unittest.TestCase):
    def test_regularized_proposal(self):
        p = validate_proposal({"family":"regularized_throat", "alpha":0.7, "constant":1.1, "floor":0.08}, 2)
        self.assertEqual(p["family"], "regularized_throat")
        self.assertAlmostEqual(p["alpha"], 0.7)

    def test_reject_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_proposal({"family":"power_law", "alpha":4, "constant":1}, 1)

    def test_valid_group_score(self):
        rows = [
            {"mesh_requirement_met":True,"converged_reason":2,"relative_true_residual":1e-9,"iterations":30},
            {"mesh_requirement_met":True,"converged_reason":2,"relative_true_residual":1e-9,"iterations":32},
        ]
        result = evaluate_group(rows)
        self.assertTrue(result["valid"])
        self.assertEqual(result["max_iterations"], 32)

    def test_invalid_mesh_is_failure(self):
        rows = [{"mesh_requirement_met":False,"converged_reason":2,"relative_true_residual":1e-9,"iterations":10}]
        self.assertFalse(evaluate_group(rows)["valid"])

if __name__ == "__main__":
    unittest.main()

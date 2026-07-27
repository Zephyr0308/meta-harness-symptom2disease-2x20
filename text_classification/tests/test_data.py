from __future__ import annotations

import unittest

from text_classification.data import (
    extract_final_answer,
    get_evaluator,
    load_dataset_for_eval,
    load_dataset_splits,
    load_dataset_splits_3way,
    load_mce_dataset,
)


class Symptom2DiseaseDataTests(unittest.TestCase):
    def test_all_vendored_splits_load(self) -> None:
        expected = {"train": 200, "val": 50, "test": 212}
        for split, count in expected.items():
            with self.subTest(split=split):
                examples = load_mce_dataset("Symptom2Disease", split)
                self.assertEqual(len(examples), count)
                self.assertTrue({"input", "target"}.issubset(examples[0]))
                self.assertTrue(examples[0]["input"])
                self.assertTrue(examples[0]["target"])

    def test_prompt_matches_symptom_task_template(self) -> None:
        prompt = load_mce_dataset("Symptom2Disease", "train")[0]["input"]
        self.assertIn("## Patient Symptoms", prompt)
        self.assertIn("[DIAGNOSIS]diagnosis_name[/DIAGNOSIS]", prompt)

    def test_eval_loader_limit_and_evaluator(self) -> None:
        examples, evaluator = load_dataset_for_eval(
            "Symptom2Disease",
            num_examples=7,
            shuffle_seed=42,
        )
        self.assertEqual(len(examples), 7)
        self.assertTrue(callable(evaluator))

    def test_two_way_split_uses_requested_counts(self) -> None:
        train, test, evaluator = load_dataset_splits(
            "Symptom2Disease",
            num_train=11,
            num_test=13,
            shuffle_seed=42,
        )
        self.assertEqual((len(train), len(test)), (11, 13))
        self.assertTrue(callable(evaluator))

    def test_three_way_split_uses_requested_counts(self) -> None:
        train, val, test, evaluator = load_dataset_splits_3way(
            "Symptom2Disease",
            num_train=17,
            num_val=19,
            num_test=23,
            shuffle_seed=42,
        )
        self.assertEqual((len(train), len(val), len(test)), (17, 19, 23))
        self.assertTrue(callable(evaluator))

    def test_extract_final_answer_handles_json_and_fallback(self) -> None:
        self.assertEqual(extract_final_answer('{"final_answer":"abc"}'), "abc")
        self.assertEqual(
            extract_final_answer('```json\n{"final_answer":"xyz"}\n```'),
            "xyz",
        )
        self.assertEqual(extract_final_answer("raw text"), "raw text")

    def test_symptom_evaluator_accepts_tagged_answer(self) -> None:
        evaluator = get_evaluator("Symptom2Disease")
        self.assertTrue(
            evaluator(
                "[DIAGNOSIS]Diabetes[/DIAGNOSIS]",
                "diabetes",
            )
        )

    def test_symptom_evaluator_rejects_wrong_answer(self) -> None:
        evaluator = get_evaluator("Symptom2Disease")
        self.assertFalse(
            evaluator(
                "[DIAGNOSIS]Migraine[/DIAGNOSIS]",
                "diabetes",
            )
        )


if __name__ == "__main__":
    unittest.main()

import unittest

from pydantic import ValidationError
from src.schemas import CustomerInput
from src.synthetic_data import generate_batch


class TestCustomerValidation(unittest.TestCase):

    def setUp(self):

        self.customer = generate_batch(
            n=1,
            seed=42
        )[0]["features"]

    def test_valid_customer(self):

        CustomerInput.model_validate(self.customer)

    def test_negative_tenure(self):

        self.customer["Tenure Months"] = -10

        with self.assertRaises(ValidationError):
            CustomerInput.model_validate(self.customer)

    def test_invalid_contract(self):

        self.customer["Contract"] = "Invalid contract"

        with self.assertRaises(ValidationError):
            CustomerInput.model_validate(self.customer)

    def test_missing_feature(self):

        del self.customer["Monthly Charges"]

        with self.assertRaises(ValidationError):
            CustomerInput.model_validate(self.customer)

    def test_negative_charges(self):

        self.customer["Monthly Charges"] = -50

        with self.assertRaises(ValidationError):
            CustomerInput.model_validate(self.customer)

    def test_inconsistent_services(self):

        self.customer["Internet Service"] = "No"
        self.customer["Streaming TV"] = "Yes"

        with self.assertRaises(ValidationError):
            CustomerInput.model_validate(self.customer)

    def test_target_leakage(self):

        self.customer["actual_churn"] = 1

        with self.assertRaises(ValidationError):
            CustomerInput.model_validate(self.customer)

    def test_generated_batch(self):

        for record in generate_batch(n=1000, seed=42):

            CustomerInput.model_validate(
                record["features"]
            )


if __name__ == "__main__":
    unittest.main()
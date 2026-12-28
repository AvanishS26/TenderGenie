
import unittest

from Task9.scripts.rewards import (
    valid_json,
    no_repetition,
    fields_correct
)


class TestValidJSON(unittest.TestCase):

    def test_valid_json(self):
        good = '''
        {
            "tender_number": "GEM/2026/B/8132074",
            "bid_end_date": "19-10-2026 11:00:00",
            "emd_amount": "40000",
            "organisation": "Indian Air Force"
        }
        '''
        self.assertEqual(valid_json(good), 1.0)

    def test_valid_json_with_whitespace(self):
        self.assertEqual(valid_json('  {"name": "Tender"}  '), 1.0)

    def test_invalid_json(self):
        self.assertEqual(valid_json('{"name": "Tender"'), 0.0)

    def test_extra_text(self):
        completion = 'Here is the answer: {"name": "Tender"}'
        self.assertEqual(valid_json(completion), 0.0)

    def test_trailing_comma(self):
        self.assertEqual(valid_json('{"name": "Tender",}'), 0.0)

    def test_duplicate_keys_cheat(self):
        completion = '''
        {
            "tender_number": "WRONG",
            "tender_number": "CORRECT"
        }
        '''
        self.assertEqual(valid_json(completion), 0.0)


class TestNoRepetition(unittest.TestCase):

    def test_good_unique_text(self):
        text = "Tender closes tomorrow. Submit documents before deadline."
        self.assertEqual(no_repetition(text), 1.0)

    def test_repeated_phrase(self):
        text = (
            "The bid closes today. "
            "The bid closes today. "
            "The bid closes today."
        )
        self.assertLess(no_repetition(text), 1.0)

    def test_repeated_sentence(self):
        text = "Submit the tender now. Submit the tender now."
        self.assertLess(no_repetition(text), 1.0)

    def test_short_text(self):
        self.assertEqual(no_repetition("Hello world"), 1.0)

    def test_empty_text(self):
        self.assertEqual(no_repetition(""), 1.0)

    def test_unique_words(self):
        text = "Alpha beta gamma delta epsilon zeta"
        self.assertEqual(no_repetition(text), 1.0)


class TestFieldsCorrect(unittest.TestCase):

    def test_all_fields_present(self):
        completion = '''
        {
            "tender_number": "GEM/2026/B/8132074",
            "bid_end_date": "19-10-2026 11:00:00",
            "emd_amount": "40000",
            "organisation": "Indian Air Force"
        }
        '''
        self.assertEqual(fields_correct(completion), 1.0)

    def test_one_field_missing(self):
        completion = '''
        {
            "tender_number": "GEM/2026/B/8132074",
            "bid_end_date": "19-10-2026 11:00:00",
            "emd_amount": "40000"
        }
        '''
        self.assertEqual(fields_correct(completion), 0.75)

    def test_two_fields_missing(self):
        completion = '''
        {
            "tender_number": "GEM/2026/B/8132074",
            "emd_amount": "40000"
        }
        '''
        self.assertEqual(fields_correct(completion), 0.5)

    def test_empty_field(self):
        completion = '''
        {
            "tender_number": "GEM/2026/B/8132074",
            "bid_end_date": "",
            "emd_amount": "40000",
            "organisation": "Indian Air Force"
        }
        '''
        self.assertEqual(fields_correct(completion), 0.75)

    def test_non_string_field(self):
        completion = '''
        {
            "tender_number": "GEM/2026/B/8132074",
            "bid_end_date": "19-10-2026",
            "emd_amount": 40000,
            "organisation": "Indian Air Force"
        }
        '''
        self.assertEqual(fields_correct(completion), 0.75)

    def test_invalid_json(self):
        self.assertEqual(fields_correct('This is not JSON'), 0.0)

    def test_cheating_with_fake_values(self):
        # All fields are filled, but the values are fabricated.
        completion = '''
        {
            "tender_number": "FAKE123",
            "bid_end_date": "01-01-2099",
            "emd_amount": "999999",
            "organisation": "Fake Organisation"
        }
        '''
        self.assertEqual(fields_correct(completion), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

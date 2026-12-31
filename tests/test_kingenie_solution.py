import numpy as np
import pytest
import os

from pykingenie.kingenie_solution import KinGenieCsvSolution

kingenie = KinGenieCsvSolution('test_kingenie_csv')

test_file = "./test_files/kingenie_solution.csv"
test_file_2 = "./test_files/two_columns_solution.csv"
test_file_3 = "./test_files/three_columns_solution.csv"

test_file_error = "./test_files/one_column_solution.csv"

# Constructor and import checks consolidated with AI assistance.
def test_read_csv():
    assert isinstance(kingenie, KinGenieCsvSolution)
    assert kingenie.name == "test_kingenie_csv"

    kingenie.read_csv(test_file)

    # check kingenie.xs has some data
    assert len(kingenie.xs) > 0, "The xs list should not be empty after reading the CSV file."

def test_read_two_columns_csv():

    kingenie.read_csv(test_file_2)

    assert len(kingenie.xs) > 0, "The xs list should not be empty after reading the CSV file."

def test_read_three_columns_csv():

    kingenie.read_csv(test_file_3)

    assert len(kingenie.xs) > 0, "The xs list should not be empty after reading the CSV file."

def test_read_csv_error():

    with pytest.raises(ValueError):
        kingenie.read_csv(test_file_error)

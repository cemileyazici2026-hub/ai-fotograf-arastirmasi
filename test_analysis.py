import pandas as pd

df = pd.read_csv("responses_task.csv")

def test_dataset_shape():
    assert df.shape == (11170, 9)

def test_missing_values():
    assert df.isnull().sum().sum() == 0

def test_required_columns():
    assert "ground_truth" in df.columns
    assert "ai_confidence_score" in df.columns

def test_categories():
    assert df["ground_truth"].nunique() == 3

def test_final_response():
    assert df["effective_final_response"].notnull().all()

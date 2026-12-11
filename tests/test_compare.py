import json
import pytest
from src.compare import compare

def create_run(path, mode, seed=42):
    path.mkdir()
    meta = dict(normalization=mode, seed=seed, epochs=2, batch_size=128,
                training_count=54000, validation_count=6000, tensorflow="fixture",
                parameters=93322, selection="minimum validation loss")
    (path/"metadata.json").write_text(json.dumps(meta))
    (path/"history.json").write_text(json.dumps({"val_loss":[.5,.4],"val_accuracy":[.7,.8]}))
    return path

def test_validation_only_comparison(tmp_path):
    a = create_run(tmp_path/"a","single")
    b = create_run(tmp_path/"b","double_control")
    result = compare(a,b)
    assert result["single"]["selected_epoch"] == 2
    assert not result["test_data_used"]

def test_reject_uncontrolled_seed(tmp_path):
    a = create_run(tmp_path/"a","single")
    b = create_run(tmp_path/"b","double_control",seed=43)
    with pytest.raises(ValueError,match="seed"):
        compare(a,b)

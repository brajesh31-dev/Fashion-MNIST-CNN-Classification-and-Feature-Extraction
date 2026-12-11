import numpy as np
import pytest
from src.model import build_model
from src.explain import gradcam
from src.error_analysis import summarize_errors

def test_gradcam_shape_and_range():
    raw=np.random.default_rng(42).integers(0,256,(28,28),dtype=np.uint8)
    heat,selected=gradcam(build_model(),raw,class_id=3)
    assert selected==3 and heat.shape==(3,3)
    assert np.isfinite(heat).all() and heat.min()>=0 and heat.max()<=1

def test_gradcam_invalid_class():
    with pytest.raises(ValueError):
        gradcam(build_model(),np.zeros((28,28),dtype=np.uint8),class_id=10)

def test_error_summary_order():
    scores=np.eye(10)[[2,1,2]]*.9+.01
    result=summarize_errors(np.array([0,1,0]),scores)
    assert result["error_count"]==2
    assert result["confused_pairs"][0]["count"]==2
    assert [x["index"] for x in result["examples"]]==[0,2]

def test_reject_bad_scores():
    with pytest.raises(ValueError):
        summarize_errors(np.array([0]),np.zeros((1,10)))

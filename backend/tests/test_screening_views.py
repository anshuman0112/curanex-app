"""Exercise decision logic with controlled worker outputs, no patient data."""
import base64
import io
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from workers.torch.adapters.joystonmenezes_xray_vision import Adapter as Arm
from workers.torch.adapters.malaria_cell_check import Adapter as Cell


def test_xray_study_mean_uses_raw_scores():
    model = Arm()
    model.meta = {"threshold": 0.4}
    model._score = Mock(side_effect=[0.25, 0.65])
    result = model.predict({"image_b64": "front", "additional_views": ["side"]})
    assert result.label.startswith("Possible")
    assert result.probabilities == {}
    assert "2 views" in result.warnings[-1]
    with pytest.raises(ValueError, match="duplicate"):
        model.predict({"image_b64": "front", "additional_views": ["front"]})
    assert model.validate({"image_b64": "front", "additional_views": ["2", "3", "4", "5"]})


def test_malaria_disagreement_is_not_a_clear_result():
    model = Cell()
    model.meta = {"labels": ["Parasitized", model.clear], "thresholds": [0.98, 0.02]}
    model.session = Mock()
    model.prep = Mock(return_value=np.ones((1, 3, 224, 224)))
    model.session.run.side_effect = [[np.array([[0.94, 0.06]])], [np.array([[0.99, 0.01]])]]
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (190, 80, 210)).save(buf, "PNG")
    result = model.predict({"image_b64": base64.b64encode(buf.getvalue()).decode()})
    assert "Inconclusive" in result.label
    assert result.probabilities == {}
    assert result.warnings

from unittest.mock import Mock
import pytest
from leafapp.model_manager import ModelManager

def test_model_loading_and_switching(tmp_path):
    model_dirs = {
        f"Model {i}": tmp_path / f"model-{i}"
        for i in range(1, 4)
    }

    def load_classifier(path):
        classifier = Mock()
        classifier.top_k.return_value = [(path.name, 1.0)]
        return classifier

    loader = Mock(side_effect=load_classifier)
    manager = ModelManager(model_dirs, loader=loader)
    image = object()

    loader.assert_not_called()
    selections = [1, 1, 2, 3, 1]

    for i in selections:
        assert manager.top_k(f"Model {i}", image) == [
            (f"model-{i}", 1.0)
        ]
    assert [call.args[0] for call in loader.call_args_list] == [
        model_dirs[f"Model {i}"] for i in [1, 2, 3, 1]
    ]

def test_unknown_model_is_rejected(tmp_path):
    loader = Mock()
    manager = ModelManager({"Model 1": tmp_path}, loader=loader)
    with pytest.raises(ValueError, match="Unknown model"):
        manager.top_k("Unknown", object())
    loader.assert_not_called()
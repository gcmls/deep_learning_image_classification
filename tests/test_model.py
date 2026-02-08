from dl_image_classification.model import build_cnn


def test_model_builds():
    model = build_cnn()
    assert model.input_shape == (None, 32, 32, 3)
    assert model.output_shape[-1] == 10

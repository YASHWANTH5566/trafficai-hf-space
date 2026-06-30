"""
Regression test for the shared-model threading bug: ultralytics' YOLO.track()
mutates the model object in place (fuses conv+batchnorm on first call) and
is not safe to share across concurrently-running lane threads. This test
doesn't run real inference (no GPU/weights needed) - it verifies the
structural fix: VideoEngine must create one model instance per lane via
_load_model_instance(), never reuse a single instance across lanes.
"""
from unittest.mock import MagicMock, patch

from app.core.config import LANE_NAMES
from app.core.video_engine import VideoEngine


def test_each_lane_gets_its_own_model_instance():
    created_models = []

    def fake_load(self, lane):
        m = MagicMock(name=f"model-{lane}")
        created_models.append(m)
        return m

    with patch.object(VideoEngine, "_load_model_instance", fake_load), \
         patch("app.core.lane_pipeline.LanePipeline.start", lambda self: None):
        engine = VideoEngine()
        engine.start()

    # One model instance must have been created per lane...
    assert len(created_models) == len(LANE_NAMES)
    # ...and they must all be distinct objects (no two lanes sharing one).
    assert len(set(id(m) for m in created_models)) == len(LANE_NAMES)

    # Each pipeline must hold the specific model instance created for it,
    # not some shared singleton.
    for lane, pipeline in engine._pipelines.items():
        assert pipeline._model in created_models

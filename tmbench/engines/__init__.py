"""Engine registry. StitchPullEngine is the primary study method."""
from .adaptive_learner import AdaptiveLearnerEngine
from .hand_landmarks import HandLandmarkEngine
from .motion_energy import MotionEnergyEngine
from .optical_flow import OpticalFlowEngine
from .repnet_tf_legacy import RepNetTFLegacyEngine
from .repnet_torch import RepNetTorchEngine
from .stitch_pull import StitchPullEngine
from .transrac_official import TransRACEngine
from .yolo11_pose import YOLO11PoseEngine

# Primary study method + confirming/second-opinion engines
ENGINES = {e.id: e for e in [
    StitchPullEngine(),
    HandLandmarkEngine(),
    RepNetTorchEngine(),
    OpticalFlowEngine(),
    YOLO11PoseEngine(),
    TransRACEngine(),
]}

# Legacy / unvalidated archival engines (excluded from primary study UI)
LEGACY_ENGINES = {e.id: e for e in [
    AdaptiveLearnerEngine(),
    MotionEnergyEngine(),
    RepNetTFLegacyEngine(),
]}


def engine_status():
    """{engine_id: (available, message)} - never raises."""
    out = {}
    for eid, e in ENGINES.items():
        try:
            out[eid] = e.check()
        except Exception as ex:   # a broken install must not break the app
            out[eid] = (False, f"Check failed: {ex}")
    return out

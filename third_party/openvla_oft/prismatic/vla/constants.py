"""OFT's robot constants. Upstream hard-codes them per robot; here ACTION_DIM, PROPRIO_DIM and
NUM_ACTIONS_CHUNK come from RPS_ACTION_DIM, RPS_STATE_DIM and RPS_ACTION_HORIZON, which
robot_policy_suite.methods.openvla.model.configure sets from the experiment before any OFT module is
imported."""
import os
from enum import Enum

IGNORE_INDEX = -100
ACTION_TOKEN_BEGIN_IDX = 31743
STOP_INDEX = 2


class NormalizationType(str, Enum):
    NORMAL = "normal"
    BOUNDS = "bounds"
    BOUNDS_Q99 = "bounds_q99"


ACTION_DIM = int(os.environ["RPS_ACTION_DIM"])
PROPRIO_DIM = int(os.environ["RPS_STATE_DIM"])
NUM_ACTIONS_CHUNK = int(os.environ["RPS_ACTION_HORIZON"])
ACTION_PROPRIO_NORMALIZATION_TYPE = NormalizationType.BOUNDS_Q99
# ee6d20_anchor / ee_* spaces (20, 20), joint_* spaces (14, 14), xr1_arms_delta14 (14, 60).
if (ACTION_DIM, PROPRIO_DIM) not in {(20, 20), (14, 14), (14, 60)} or NUM_ACTIONS_CHUNK < 1:
    raise ValueError("Unsupported action/state widths; see robot_policy_suite.data.actions.dimensions")

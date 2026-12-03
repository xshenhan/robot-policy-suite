"""The XR1 action schema: local deltas, compiled arrays, statistics, OpenVLA-OFT widths, aligned preparation."""

import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_policy_suite.config import write_json
from robot_policy_suite.data import xr1
from robot_policy_suite.data.dataset import RobotDataset
from robot_policy_suite.data.manifest import create
from robot_policy_suite.data.normalize import Normalizer, compute


def trajectory(n=35):
    """Return an `n`-frame two-arm episode whose actions are a fixed local offset and rotation from the state."""
    ep = dict(num_frames=n, proprios={}, actions={}, observations={}, action_excluded_dims=[16,17,18,19])
    for side, sign in (("left", 1), ("right", -1)):
        rotation = Rotation.from_euler("xyz", [[.2, sign * .4, i * .03] for i in range(n)]).as_matrix()
        position = np.array([[i * .001, sign * .2, .5] for i in range(n)], np.float32)
        local = np.array([.01, -.02, .03])
        relative = Rotation.from_rotvec([.04, -.03, sign * .02]).as_matrix()
        for group, pos, rot, grip in (("proprios",position,rotation,0.),
                                      ("actions", position + np.einsum("nij,j->ni",rotation,local), rotation @ relative,.15)):
            ep[group][f"{side}_ee_pos"] = pos.tolist()
            ep[group][f"{side}_ee_rotm"] = rot.reshape(n,9).tolist()
            ep[group][f"{side}_gripper_pos"] = np.full((n,1),grip).tolist()
        ep["proprios"][f"{side}_arm_joint"] = np.tile(np.arange(6)/10,(n,1)).tolist()
    ep['proprios']['waist_pos'] = np.full((n,1),.3).tolist()
    return ep


def test_xr1_local_deltas_state_tail_and_inverse():
    """Actions are deltas in the end-effector frame, the state is zero-padded to 60 columns, the tail
    repeats the last action, and decoding restores the recorded targets."""
    ep = trajectory()
    array = xr1.snapshot(ep)
    state, actions, mask = xr1.sample(array,0,30)
    np.testing.assert_allclose(actions[0,:3],[.01,-.02,.03],atol=1e-7)
    np.testing.assert_allclose(actions[0,7:10],[.01,-.02,.03],atol=1e-7)
    np.testing.assert_allclose(actions[0,3:6],[.04,-.03,.02],atol=2e-5)
    np.testing.assert_allclose(actions[0,6],.15,atol=1e-7)
    assert state.shape == (60,) and np.all(state[17:] == 0)
    np.testing.assert_allclose(state[:6],np.arange(6)/10)
    proprio = {'waist_pos': np.array([.3])}
    for side in ('left','right'):
        for key in ('ee_pos','gripper_pos','arm_joint'):
            proprio[f'{side}_{key}'] = np.array(ep['proprios'][f'{side}_{key}'][0])
        proprio[f'{side}_ee_aa'] = Rotation.from_matrix(np.array(ep['proprios'][f'{side}_ee_rotm'][0]).reshape(3,3)).as_rotvec()
    # Targets retain exact robot-space semantics after decoding local rotation/position deltas.
    plan=xr1.absolute_plan(actions,proprio)
    for side in ('left','right'):
        np.testing.assert_allclose(plan[f'{side}_ee_pos'],ep['actions'][f'{side}_ee_pos'][:30],atol=1e-7)
        np.testing.assert_allclose(Rotation.from_rotvec(plan[f'{side}_ee_aa']).as_matrix(),np.array(ep['actions'][f'{side}_ee_rotm'][:30]).reshape(30,3,3),atol=2e-5)
        np.testing.assert_allclose(plan[f'{side}_gripper_pos'],ep['actions'][f'{side}_gripper_pos'][:30],atol=1e-7)
    # From frame 33 only two of the 30 steps exist; the rest repeats the last one and is masked.
    _, tail, mask=xr1.sample(array,33,30)
    assert mask.sum() == 2 * 14
    np.testing.assert_allclose(tail[2:],np.tile(tail[1],(28,1)))
    complete=xr1.complete_chunks(array,30)
    for anchor in (0,5):
        np.testing.assert_allclose(complete[anchor],xr1.sample(array,anchor,30)[1],atol=1e-7)


@pytest.fixture
def video_30fps(tmp_path):
    """A black 35-frame MJPG video at 30 FPS."""
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "camera.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    assert writer.isOpened()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    for _ in range(35):
        writer.write(frame)
    writer.release()
    return path


def test_manifest_compiled_raw_and_full_statistics(tmp_path, video_30fps):
    """Compiled arrays yield the same samples as the raw JSON, and statistics cover every complete chunk."""
    ep=trajectory()
    file=tmp_path/'source/ep.json'
    ep['observations']={c:[dict(path=str(video_30fps),start=0,end=35,fps=30)] for c in ('ego','wrist_left','wrist_right')}
    write_json(file,ep)
    cfg=dict(task='pack_object',prompt='pack the object',data=dict(action_schema=xr1.SCHEMA,roots=[str(file.parent)],fps=30,cameras=list(ep['observations']),compile_arrays=True,min_frames=1,expected_episodes=1,expected_frames=35))
    manifest=tmp_path/'prepared/manifest.json'
    result=create(cfg,manifest,30)
    ds=RobotDataset(manifest,30)
    assert len(ds)==35
    # The same manifest without array paths reads the JSON annotations directly.
    raw=copy.deepcopy(result)
    for row in raw['episodes']:
        row.pop('array_path')
    raw_manifest=tmp_path/'raw.json';write_json(raw_manifest,raw)
    for index in (0,5,34):
        a,b=ds.raw(index,images=False),RobotDataset(raw_manifest,30).raw(index,images=False)
        np.testing.assert_array_equal(a['state'],b['state'])
        np.testing.assert_allclose(a['action'],b['action'])
        np.testing.assert_array_equal(a['action_mask'],b['action_mask'])
    output=tmp_path/'normalize.json';stats=compute(manifest,output,30)
    assert stats['normalization_anchors']==6  # 35 frames and horizon 30 give 6 complete chunks.
    actions=xr1.complete_chunks(xr1.snapshot(ep),30)
    np.testing.assert_allclose(stats['action']['mean'],actions.mean(0,dtype=np.float64),atol=1e-9)
    normalizer=Normalizer(output)
    np.testing.assert_allclose(normalizer.transform(normalizer.transform(actions,'action'),'action',inverse=True),actions,atol=1e-7)
    # Padding state columns stay zero after normalization.
    assert np.all(normalizer.transform(ds.raw(0,images=False)['state'],'state')[17:]==0)


def test_oft_14d_tokens_and_60d_proprio_in_fresh_process():
    """OpenVLA-OFT configured for XR1 uses 14-D actions, a 60-D proprio and 30-step chunks.

    Runs in a fresh process because prismatic fixes these dimensions when its constants are imported.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    code='''
import numpy as np
import torch
from robot_policy_suite.config import experiment
from robot_policy_suite.methods.openvla.model import Collator, configure
cfg=experiment('tests/fixtures/xr1_task.yaml','tests/fixtures/openvla_xr1.yaml')
configure(cfg)
from prismatic.training.train_utils import get_current_action_mask,get_next_actions_mask
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
from prismatic.vla.constants import ACTION_DIM,PROPRIO_DIM,NUM_ACTIONS_CHUNK
assert (ACTION_DIM,PROPRIO_DIM,NUM_ACTIONS_CHUNK)==(14,60,30)
class Tokenizer:
    pad_token_id=0
    def __call__(self,*args,**kwargs):
        return type('TokenResult',(),dict(input_ids=[1,42]))()
class Processor:
    tokenizer=Tokenizer()
    def image_processor(self,*args,**kwargs):
        return dict(pixel_values=torch.zeros(1,6,8,8))
class Norm:
    def transform(self,x,*args):return x
mask=np.zeros((30,14),np.float32);mask[:2]=1
sample=dict(prompt='pack the object',state=np.zeros(60,np.float32),action=np.zeros((30,14),np.float32),action_mask=mask,images={c:np.zeros((1,8,8,3),np.uint8) for c in cfg['data']['cameras']})
batch=Collator(cfg,Norm(),Processor())([sample])
ids=batch['labels'][:,1:]
assert get_current_action_mask(ids).sum()==14
assert get_next_actions_mask(ids).sum()==29*14
assert batch['action_mask'].sum()==2*14
assert batch['state'].shape==(1,60)
head=L1RegressionActionHead(input_dim=8,hidden_dim=16,action_dim=14)
value=head.predict_action(torch.randn(1,30*14,8))
assert value.shape==(1,30,14)
value.square().mean().backward()
assert head.model.fc1.weight.grad is not None
projector=ProprioProjector(llm_dim=8,proprio_dim=60)
assert projector(torch.zeros(1,60)).shape==(1,8)
'''
    env={**os.environ,'PYTHONPATH':os.pathsep.join(str(root/p) for p in ('src','third_party/openvla_oft'))}
    result=subprocess.run([sys.executable,'-c',code],cwd=root,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr


def test_parity_preparation_reuses_output(tmp_path, monkeypatch, video_30fps):
    """Aligned preparation writes its arrays under the output folder, masks the tail, and returns the
    same result when run again."""
    from robot_policy_suite.data import prepare_aligned
    ep = trajectory()
    ep['observations'] = {c: [dict(path=str(video_30fps), start=0, end=35, fps=30)]
                          for c in ('ego', 'wrist_left', 'wrist_right')}
    source = tmp_path / 'episode.json'
    write_json(source, ep)
    frozen = tmp_path / 'frozen.json'
    write_json(frozen, dict(kept=[dict(target=str(source), frames=35)]))
    code = tmp_path / 'xr1'
    tool = code / prepare_aligned.TOOL
    tool.parent.mkdir(parents=True)
    tool.write_text('# XR1 parity tool fixture\n')
    normalize = tmp_path / 'reference.json'
    write_json(normalize, {})
    reference = dict(code=str(code), normalize=str(normalize), action_windows=6)
    cfg = dict(task='pack_object', prompt='pack the object', data=dict(action_schema=xr1.SCHEMA, source_manifest=str(frozen),
               compile_arrays=True, cameras=list(ep['observations']), fps=30, reference=reference), policy=dict(horizon=30))
    # Skip running the reference code and report perfect parity.
    monkeypatch.setattr(prepare_aligned, 'reference_parity', lambda manifest, stats, reference: dict(
        normalization_max_abs_error=dict.fromkeys(('mean', 'std', 'q01', 'q99'), 0.0), action_max_abs_error=0.0,
        state_max_abs_error=0.0, checked_episodes=1))
    output = tmp_path / 'prepared'
    ready = prepare_aligned.prepare(cfg, output)
    assert ready['frames'] == 35 and ready['action_windows'] == 6
    ds = RobotDataset(output / 'manifest.json', 30)
    assert all(str(output) in row['array_path'] for row in ds.rows)
    np.testing.assert_array_equal(ds.raw(34, images=False)['action_mask'][1:], 0)
    assert prepare_aligned.prepare(cfg, output) == ready

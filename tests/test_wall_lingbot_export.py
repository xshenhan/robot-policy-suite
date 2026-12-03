"""Conversion of the canonical export into the WALL, LingBot and openpi training layouts."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_policy_suite.data.export.wall_lingbot import convert_vectors


def test_wall_and_lingbot_layouts_preserve_asymmetric_dual_arm_poses():
    """WALL stores the 6D rotation as matrix rows and LingBot as quaternions; both keep each arm's
    position and gripper unchanged."""
    # Distinct poses per arm catch any left/right mix-up.
    rotations = Rotation.from_euler('xyz', [[.2, -.4, .7], [-.5, .3, -.8]]).as_matrix()
    source = np.concatenate([np.r_[xyz, rot[:, 0], rot[:, 1], grip]
                             for xyz, rot, grip in zip(([.1, .2, .3], [-.6, .8, -.9]), rotations, (.25, .75), strict=True)])[None]
    wall = convert_vectors(source, 'wall')[0]
    for start, rot in zip((0, 10), rotations, strict=True):
        # Reconstruct using WALL's row convention.
        a, b = wall[start+3:start+6], wall[start+6:start+9]
        np.testing.assert_allclose(np.stack((a, b, np.cross(a, b))), rot, atol=1e-6)
        np.testing.assert_allclose(wall[start:start+3], source[0, start:start+3], atol=1e-7)
        assert wall[start+9] == source[0, start+9]
    # LingBot layout: left position and quaternion, right position and quaternion, then both grippers.
    lingbot = convert_vectors(source, 'lingbot')[0]
    np.testing.assert_allclose(Rotation.from_quat(lingbot[[3,4,5,6,10,11,12,13]].reshape(2,4)).as_matrix(), rotations, atol=1e-6)
    np.testing.assert_allclose(lingbot[:3], source[0,:3])
    np.testing.assert_allclose(lingbot[7:10], source[0,10:13])
    np.testing.assert_allclose(lingbot[14:], [.25,.75])
    with pytest.raises(ValueError, match='shape'):
        convert_vectors(source[:,:19], 'wall')


def test_openpi_cache_adds_lerobot_metadata_without_changing_actions_or_prompts(tmp_path, episode):
    import json

    import pyarrow.parquet as pq

    from robot_policy_suite.config import write_json
    from robot_policy_suite.data.export.lerobot import export as canonical_export
    from robot_policy_suite.data.export.wall_lingbot import export
    from robot_policy_suite.data.manifest import create
    ep, path, cfg = episode
    cfg['policy'] = dict(name='act', horizon=4)
    prompt = 'Pick banana, banana, apple in this order.'
    ep['prompt'] = prompt
    # Read the prompt from the episode's own `prompt` field.
    cfg['data'].update(prompt_source='field', image_size=[16,16])
    write_json(path, ep)
    manifest = tmp_path / 'manifest.json'
    create(cfg, manifest, 4)
    source = canonical_export(cfg, manifest, tmp_path / 'canonical')
    source_files = {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
    native = export(source, tmp_path / 'openpi', 'openpi')
    # Videos are linked from the canonical export, not copied.
    assert (native / 'videos').is_symlink()
    relative = 'data/chunk-000/episode_000000.parquet'
    for key in ('action','observation.state','frame_index','task_index'):
        assert pq.read_table(source / relative)[key].to_pylist() == pq.read_table(native / relative)[key].to_pylist()
    assert pq.read_table(source / relative).schema.field('timestamp').type == __import__('pyarrow').float32()
    assert pq.read_table(native / relative).schema.field('timestamp').type == __import__('pyarrow').float32()
    metadata = [json.loads(line) for line in (native / 'meta/episodes_stats.jsonl').read_text().splitlines()]
    assert metadata[0]['stats']['action']['count'] == [ep['num_frames']]
    assert json.loads((native / 'meta/tasks.jsonl').read_text())['task'] == prompt
    # The canonical export is left untouched, and exporting again returns the existing cache.
    assert {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()} == source_files
    assert export(source, native, 'openpi') == native

"""Prompt sources, the GR00T export and launch plan, ACT masking and sampling, and atomic JSON writes.

Runs without pretrained downloads, GPU jobs or robot controllers.
"""
import copy
import json
import os
import runpy
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from robot_policy_suite.config import experiment, write_json
from robot_policy_suite.data.actions import absolute_plan, chunk, sequence
from robot_policy_suite.data.dataset import RobotDataset
from robot_policy_suite.data.export.groot import GROUPS, LANGUAGE_KEY, export
from robot_policy_suite.data.instructions import episode_prompt
from robot_policy_suite.data.manifest import create
from robot_policy_suite.methods.groot.runtime import canonical_action, observation


def test_episode_instruction_adapter_preserves_order_and_counts(episode, tmp_path):
    """Per-episode prompts keep word order and repeats; XR1 conversations yield the task text, and a
    missing prompt field never falls back to the task prompt."""
    ep, file, cfg = episode
    prompt = 'Pick banana, banana, apple in this order.'
    ep['prompt'] = prompt
    cfg['data'].update(prompt_source='field', compile_arrays=True)
    write_json(file, ep)
    manifest = tmp_path / 'manifest.json'
    result = create(cfg, manifest, 4)
    assert result['episodes'][0]['prompt'] == prompt
    assert RobotDataset(manifest, 4).raw(2, images=False)['prompt'] == prompt
    conversation = {'instruction': {'general': [{'conversations': [
        {'from': 'human', 'value': '<image>\nGenerate robot actions for the task:\n' + prompt}]}]}}
    assert episode_prompt(conversation, {'prompt_source': 'xr1'}, 'wrong') == prompt
    with pytest.raises(KeyError):
        episode_prompt({}, {'prompt_source': 'field'}, 'must not fall back')


def test_groot_export_roundtrip_and_cache(episode, tmp_path, monkeypatch):
    """The GR00T export stores absolute actions, states, the prompt and the trimmed video, is reused when
    unchanged, and decodes back to RPS's anchor chunk."""
    import pyarrow.parquet as pq
    ep, file, cfg = episode
    prompt = 'Pick banana, banana, apple in this order.'
    ep['prompt'] = prompt
    cfg['data'].update(prompt_source='field', image_size=[16, 16])
    cfg['policy'] = dict(name='groot', horizon=40, execution_horizon=2)
    # Upstream relative-action statistics require at least one full 40-step window.
    ep['num_frames'] = 48
    for group in ('actions', 'proprios'):
        for name in ep[group]:
            ep[group][name] *= 4
    video_path = Path(ep['observations']['ego'][0]['path'])
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'MJPG'), 30, (32,32))
    for frame in range(50):
        writer.write(np.full((32,32,3), (frame * 10) % 256, np.uint8))
    writer.release()
    for camera in ep['observations']:
        ep['observations'][camera][0]['end'] = 50
    write_json(file, ep)
    manifest = tmp_path / 'manifest.json'
    create(cfg, manifest, 4)
    output = export(cfg, manifest, tmp_path / 'export')
    parquet = output / 'data/chunk-000/episode_000000.parquet'
    table = pq.read_table(parquet).to_pydict()
    np.testing.assert_allclose(table['action'], sequence(ep['actions']))
    np.testing.assert_allclose(table['observation.state'], sequence(ep['proprios']))
    assert json.loads((output / 'meta/tasks.jsonl').read_text())['task'] == prompt
    video = cv2.VideoCapture(str(output / 'videos/chunk-000/observation.images.ego/episode_000000.mp4'))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == ep['num_frames']
    ok, first = video.read()
    assert ok and first.mean() == pytest.approx(20, abs=4)  # The source interval begins at video frame 2.
    video.release()
    assert export(cfg, manifest, output) == output
    state = np.array(table['observation.state'][4], np.float32)
    absolute = np.array(table['action'][4:6], np.float32)
    output_actions = {k: absolute[None, :, lo:hi] for k, (lo, hi) in GROUPS.items()}
    canonical = canonical_action(output_actions, state, 2)
    np.testing.assert_allclose(canonical, chunk(ep, 4, 2), atol=1e-7)
    plan = absolute_plan(canonical, state)
    for side in ('left', 'right'):
        np.testing.assert_allclose(plan[f'{side}_ee_pos'], ep['actions'][f'{side}_ee_pos'][4:6], atol=1e-7)
    sample = dict(state=state, images={'ego': np.zeros((1,16,16,3), np.uint8)}, prompt=prompt)
    obs = observation(sample)
    assert obs['language'][LANGUAGE_KEY] == [[prompt]]
    assert obs['state']['right_position'].shape == (1,1,3)
    # With a GR00T checkout available, also read the export with GR00T's own loader and action processor.
    if os.getenv('RPS_GROOT_ROOT'):
        monkeypatch.syspath_prepend(os.environ['RPS_GROOT_ROOT'])
        from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.state_action.state_action_processor import StateActionProcessor
        from gr00t.data.stats import main as native_stats
        modality = runpy.run_path(str(output / 'rps_modality.py'))['config']
        native_stats(output, EmbodimentTag.NEW_EMBODIMENT)
        loader = LeRobotEpisodeLoader(output, modality)
        native_data = loader._load_parquet_data(0)
        assert native_data[f'language.{LANGUAGE_KEY}'].tolist() == [prompt] * ep['num_frames']
        tag = EmbodimentTag.NEW_EMBODIMENT.value
        processor = StateActionProcessor({tag: modality}, {tag: loader.get_dataset_statistics()},
                                         use_relative_action=True, clip_outliers=False)
        anchor = {k: state[None, lo:hi] for k, (lo,hi) in GROUPS.items()}
        full_absolute = np.asarray(table['action'][4:44], np.float32)
        targets = {k: full_absolute[:, lo:hi] for k, (lo,hi) in GROUPS.items()}
        normalized = processor.apply_action(copy.deepcopy(targets), tag, state=anchor)
        restored = processor.unapply_action(normalized, tag, state=anchor)
        for key in GROUPS:
            np.testing.assert_allclose(restored[key], targets[key], atol=1e-6)


def test_masked_act_loss_excludes_padding_and_disabled_dimensions():
    from robot_policy_suite.methods.act.model import masked_objective
    target = torch.zeros(1, 3, 2)
    pred = torch.tensor([[[1., 9.], [2., 9.], [100., 100.]]], requires_grad=True)
    mask = torch.tensor([[[1., 0.], [1., 0.], [0., 0.]]])
    loss = masked_objective(pred, target, mask, torch.zeros(1, 32), torch.zeros(1, 32), 10)
    # Mean L1 over the two unmasked entries, (1 + 2) / 2; the KL term vanishes for zero mean and log-variance.
    assert loss.item() == 1.5
    loss.backward()
    assert pred.grad[0, 2].abs().sum() == 0
    assert pred.grad[0, :, 1].abs().sum() == 0


def test_groot_render_preserves_effective_batch_and_shared_protocol(tmp_path, monkeypatch):
    """GR00T plans keep the effective batch, set library paths and TMPDIR, resume only from an existing
    checkpoint, serve through `rps serve`, and take the node rank from the scheduler."""
    from prepared_records import export_contract

    from robot_policy_suite.methods.groot.launch import render
    dataset = tmp_path / 'dataset'
    write_json(dataset / 'meta/info.json', dict(fps=30))
    cfg = dict(task='test', prompt='pack fruit', data=dict(action_schema='ee6d20_anchor', cameras=['ego'], image_size=[16,16]),
               policy=dict(name='groot', horizon=40, pretrained='nvidia/GR00T-N1.7-3B'),
               train=dict(batch_size=3, gradient_accumulation=4, global_batch_size=24,
                          max_steps=10000, save_interval=2000, workers=0, learning_rate=1e-4,
                          weight_decay=1e-5, warmup_steps=500),
               upstream=dict(groot=dict(dataset=str(dataset))))
    contract = dict(export_contract(cfg), horizon=40, image_size=[16, 16])
    write_json(dataset / "RPS_EXPORT.json", dict(contract=contract, cache_key="test", files={}))
    site = dict(backends=dict(groot=dict(repo=str(tmp_path), python='python')),
                training=dict(nodes=1, gpus_per_node=2))
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda repo, method: "pinned")
    site['backends']['groot']['library_paths'] = [str(tmp_path / 'ffmpeg/lib')]
    site['backends']['groot']['tmp_dir'] = str(tmp_path / 'ipc')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/existing/cuda/lib')
    plan = render(cfg, site, 'train', tmp_path / 'run')
    assert plan['env']['LD_LIBRARY_PATH'] == str(tmp_path / 'ffmpeg/lib') + ':/existing/cuda/lib'
    assert plan['env']['TMPDIR'] == str(tmp_path / 'ipc')
    # GR00T's global batch excludes accumulation: 3 per GPU x 2 GPUs = 6, times 4 steps = 24.
    assert plan['argv'][plan['argv'].index('--global-batch-size') + 1] == '6'
    assert plan['argv'][plan['argv'].index('--gradient-accumulation-steps') + 1] == '4'
    assert '--num-gpus' in plan['argv']
    resumed = copy.deepcopy(cfg)
    resumed["upstream"]["groot"]['resume_from_checkpoint'] = True
    resume_plan = render(resumed, site, 'train', tmp_path / 'run')
    assert '--resume-from-checkpoint' not in resume_plan['argv']
    (tmp_path / 'run/checkpoint-100').mkdir(parents=True)
    resume_plan = render(resumed, site, 'train', tmp_path / 'run')
    assert resume_plan['argv'][-1] == '--resume-from-checkpoint'
    assert plan['before'][0][2:4] == ['-m', 'gr00t.data.stats']
    plan["prepare"]()
    resume_plan["prepare"]()
    serve = render(cfg, site, 'serve', tmp_path / 'serve', tmp_path / 'run/checkpoint-10000')
    assert 'robot_policy_suite.cli' in serve['argv'] and '0.0.0.0' in serve['argv']
    multi = copy.deepcopy(site)
    multi['training'] = dict(nodes=2, gpus_per_node=1)
    monkeypatch.setenv('RPS_NODE_RANK', '1')
    monkeypatch.setenv('MASTER_ADDR', 'worker-zero')
    multi_plan = render(cfg, multi, 'train', tmp_path / 'multi')
    assert '--node-rank=1' in multi_plan['argv'] and '--num-gpus' in multi_plan['argv']
    monkeypatch.delenv('RPS_NODE_RANK')
    monkeypatch.setenv('RANK', '1')
    multi_node_plan = render(cfg, multi, 'train', tmp_path / 'multi-node')
    assert '--node-rank=1' in multi_node_plan['argv']
    assert '--master-addr=worker-zero' in multi_node_plan['argv']
    cfg['train']['global_batch_size'] = 12
    with pytest.raises(ValueError, match='Batch mismatch'):
        render(cfg, site, 'train', tmp_path / 'other')


def test_policy_examples_load_without_optional_backends(monkeypatch):
    monkeypatch.setenv('RPS_DATA_ROOT', '/data/episodes')
    root = Path(__file__).resolve().parents[1]
    for name in ('act', 'groot'):
        cfg = experiment(root / 'configs/tasks/instruction_task.example.yaml', root / f'configs/policies/{name}.yaml')
        assert cfg['data']['prompt_source'] == 'xr1'
        assert cfg['train']['global_batch_size'] == 384


def test_act_masked_episode_tails_and_zscore(episode, tmp_path):
    """With masked_repeat tails every frame is an anchor, steps past the end repeat the last action and are
    masked, and mean_std statistics invert exactly."""
    from robot_policy_suite.data.normalize import Normalizer, compute
    ep, _, cfg = episode
    cfg['data'].update(tail_policy='masked_repeat', normalization='mean_std', compile_arrays=True)
    manifest, stats = tmp_path / 'manifest.json', tmp_path / 'normalize.json'
    create(cfg, manifest, 4)
    ds = RobotDataset(manifest, 4)
    assert len(ds) == ep['num_frames']
    last = ds.raw(len(ds) - 1, images=False)
    assert last['action_mask'][:,0].tolist() == [1,0,0,0]
    np.testing.assert_allclose(last['action'], np.repeat(last['action'][:1],4,0))
    compute(manifest, stats, 4, max_samples=12)
    norm = Normalizer(stats)
    assert norm.stats['normalization'] == 'mean_std'
    np.testing.assert_allclose(norm.transform(norm.transform(last['action'], 'action'),'action',inverse=True), last['action'], atol=1e-6)


def test_act_epoch_sampler_covers_data_and_resumes():
    """The first epoch covers every sample across ranks, and a resumed rank continues its own schedule."""
    from robot_policy_suite.training.batches import EpochSchedule
    args = dict(length=9, batch=2, world=2, accumulation=1, steps=6, seed=3)
    ranks = [list(EpochSchedule(rank=r,start=0,**args)) for r in (0,1)]
    first_epoch = [i for step in range(3) for rank in (0,1) for i in ranks[rank][step]]
    assert set(first_epoch) == set(range(9))
    assert list(EpochSchedule(rank=1,start=4,**args)) == ranks[1][4:]


def test_concurrent_json_readers_observe_complete_documents(tmp_path):
    """Readers never see a partly written file while several threads rewrite it, and no temporary files remain."""
    from concurrent.futures import ThreadPoolExecutor
    path = tmp_path / "shared.json"
    write_json(path, {"writer": 0, "payload": "0" * 131072})

    def writer(index):
        for _ in range(20):
            write_json(path, {"writer": index, "payload": str(index) * 131072})

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(writer, index) for index in range(4)]
        while not all(future.done() for future in futures):
            value = json.loads(path.read_text())
            assert value["payload"] == str(value["writer"]) * 131072
        for future in futures:
            future.result()
    assert not list(tmp_path.glob("*.tmp"))


def test_groot_progress_reports_measured_intervals_and_resume(tmp_path):
    """Seconds per step are measured from the resumed step on, and the final summary record adds no row."""
    from robot_policy_suite.methods.groot.upstream_entry import ProgressWriter
    now = [0.0]
    writer = ProgressWriter(tmp_path, 128, clock=lambda: now[0])
    writer.begin(100)
    now[0] = 20.0
    writer.log(110, {"loss": 0.5})
    now[0] = 35.0
    writer.log(120, {"loss": 0.25})
    writer.log(120, {"train_runtime": 35})
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [110, 120]
    assert [row["seconds_per_step"] for row in rows] == [2.0, 1.5]
    assert all(row["global_batch"] == 128 for row in rows)
    assert json.loads((tmp_path / "progress.json").read_text()) == {"step": 120}

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from cardiacscan.capture import Capture
from cardiacscan.comparison import check_pair, packets_for
from cardiacscan.media_audit import verify_fk,check_control_frame
from cardiacscan.onset import shifts
from cardiacscan.render import recorded_follow, video_indices
from cardiacscan.visual.recording import Recording


class Sample:
    """模拟 50 Hz 相机。每个块包含三个数据包，最后一块未满。"""
    chunk = 3
    total = 8
    hz = 50
    info = {'released': True, 'reached': True}
    block = Recording.block
    selection = Recording.selection
    history = Recording.history
    packet = Recording.packet
    arc = np.arange(9)
    lanes = np.arange(9)
    roi = np.ones((2, 2), bool)

    def __init__(self, folder):
        self.folder = folder
        capture = Capture(folder, self.chunk)
        for i, stage in enumerate(['ramp']+['follow']*6+['release'], start=1):
            tick = (i*125+49)//50
            packet = dict(index=i, tick=tick, support=np.ones((2, 2), np.uint8))
            row = [tick, stage, i, i*.1, 1.]+[0.]*14
            capture.after(packet, row)
            capture.after(None, row)
        capture.flush()
        (folder/'summary.json').touch()


class CaptureAndPlayback(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rec = Sample(Path(tmp.name))

    def tearDown(self):
        self.rec.block.cache_clear()

    def test_final_chunk_and_frame_timing(self):
        self.assertEqual(len(self.rec.block(2)['index']), 2)
        for i in range(1, 9):
            p = self.rec.packet(i)
            self.assertEqual(p['index'], i)
            self.assertEqual(p['coverage'], 1.)
            self.assertEqual(p['lane'], i)
            self.assertAlmostEqual(p['time'], p['tick']/125)
        with self.assertRaises(IndexError):
            self.rec.packet(9)

    def test_video_bound_to_first_servo_tick_target_and_mode(self):
        b = self.rec.block(0)
        s = dict(stage=np.r_[np.zeros(4),np.ones(4)],target_n=np.ones(8),compensating=np.zeros(8))
        check_control_frame(b,s,self.rec.hz)
        for key,wrong in [('tick',[4,5,8]),('stage',['follow']*3),('target_n',[1.,1.,.9]),('tracking',[0,1,0])]:
            with self.subTest(key=key),self.assertRaises(AssertionError):
                check_control_frame(dict(b,**{key:np.array(wrong)}),s,self.rec.hz)

    def test_force_history_across_chunks(self):
        data = self.rec.history(7, .1)
        np.testing.assert_allclose(data, [[1.]*5, [.3, .4, .5, .6, .7]])

    def test_streamed_and_completed_indices_include_tail_once(self):
        args = SimpleNamespace(start=None, speed=1, fps=25, follow_recording=False, all_phases=False)
        expected = [2, 4, 6, 7]
        np.testing.assert_array_equal(video_indices(self.rec, args), expected)
        self.assertEqual(list(recorded_follow(self.rec, 25, 1)), expected)
        self.assertEqual(list(recorded_follow(self.rec, 25, 8)), [2, 7])

    def test_cycle_keeps_first_and_last_even_for_large_stride(self):
        args = SimpleNamespace(start=None, speed=8, fps=25, follow_recording=False, all_phases=True)
        np.testing.assert_array_equal(video_indices(self.rec, args), [1, 8])

    def test_reject_out_of_range_and_fractional_streaming(self):
        with self.assertRaises(ValueError):
            self.rec.selection(.1, .3, 25, 1)
        with self.assertRaises(ValueError):
            self.rec.selection(.0, .01, 50, .5)
        with self.assertRaises(ValueError):
            list(recorded_follow(self.rec, 24, 1))

    def test_fk_audit_rejects_wrong_probe(self):
        rig = SimpleNamespace(links=[('base', np.eye(4)), ('joint', np.eye(4))],
                              tool=np.eye(4), mount=np.eye(4))
        block = dict(probe=np.eye(4)[None], q=np.zeros((1, 1)))
        self.assertEqual(verify_fk(rig, block), 0.)
        block['probe'][0, 2, 3] = .002
        with self.assertRaises(ValueError):
            verify_fk(rig, block)


def example_pair(shift=0):
    info = dict(config={}, route_sha256='a', usforce_sha256='b', sources={}, tracker={},
                renal_sources={}, kidney={}, options=dict(kidney='long', raw=False, length=24, lanes=[8,8]))
    def packet(key):
        return dict(stage='follow', motion=np.eye(4), tick=key*5//2+shift)
    return SimpleNamespace(rec=SimpleNamespace(info=info, hz=50, packet=packet), start=48, duration=32)


class PairedEvidence(TestCase):
    def test_integer_alignment_both_sides(self):
        runs = (example_pair(), example_pair())
        ids = check_pair(runs, 25)
        np.testing.assert_array_equal(ids, np.arange(2400, 4000, 2))
        a, b = packets_for(runs, ids[0])
        self.assertEqual(a['tick'], b['tick'])
        with self.assertRaises(ValueError):
            check_pair(runs, 24)

    def test_reject_one_tick_offset(self):
        with self.assertRaises(ValueError):
            packets_for((example_pair(), example_pair(1)), 2400)

    def test_yaw_crosses_rotation_gate_only(self):
        ctrl = dict(motion_period_s=32, motion_yaw_deg=6.5, motion_mm=[0., 0., 0.])
        dist, angle = shifts(np.array([0., 8.]), np.array([[0., 20.]]), ctrl)
        np.testing.assert_allclose(angle, [0., 6.5])
        self.assertLess(dist.max(), 5.)
        self.assertAlmostEqual(dist[-1], 40*np.sin(np.radians(6.5)/2))

    def test_translation_remains_in_deadband(self):
        ctrl = dict(motion_period_s=32, motion_yaw_deg=0, motion_mm=[3., 0., 0.])
        dist, angle = shifts(np.array([0., 8., 24.]), np.array([[0., 0.]]), ctrl)
        np.testing.assert_allclose(dist, [0., 3., 3.])
        np.testing.assert_allclose(angle, 0.)

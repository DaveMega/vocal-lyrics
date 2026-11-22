"""Prepare all versions: same cache keys as a normal click, skip cached, background progress."""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import app


def _ui_body(gender="male", voice_engine="auto", read_only=True, pacing="", liaison=True,
             speed=0.85, dictation=False, slow_voice=False):
    """What the page POSTs to /api/render for a Read, then sung click."""
    p = {"kind": "read", "speed": speed, "gender": gender, "read_only": read_only,
         "dictation": dictation, "liaison": liaison, "slow_voice": slow_voice,
         "voice_engine": voice_engine}
    if pacing:
        p["pacing"] = pacing
    return p


class Keys(unittest.TestCase):
    def test_four_choices(self):
        reqs = app.prepare_requests("male", "auto", True, 0.85)
        self.assertEqual([r["id"] for r in reqs], ["off", "comma", "medium", "stop"])
        self.assertEqual([r["label"] for r in reqs],
                         ["Off", "Short (comma)", "Medium", "Long (full stop)"])

    def test_keys_match_a_normal_click(self):
        jid = "0123456789ab"
        for pace, prep_id in (("", "off"), ("comma", "comma"), ("medium", "medium"), ("stop", "stop")):
            ui = _ui_body(pacing=pace, speed=0.85)
            prep = next(x for x in app.prepare_requests("male", "auto", True, 0.85) if x["id"] == prep_id)
            self.assertEqual(app._norm_params(ui), app._norm_params(prep["params"]), pace)
            self.assertEqual(app._render_key(jid, app._render_q_for(ui))[0],
                             app._render_key(jid, app._render_q_for(prep["params"]))[0], pace)

    def test_piper_and_speed_change_the_key(self):
        jid = "0123456789ab"
        auto = app._render_key(jid, app._render_q_for(_ui_body(pacing="comma")))[0]
        piper = app._render_key(jid, app._render_q_for(_ui_body(pacing="comma", voice_engine="piper")))[0]
        self.assertNotEqual(auto, piper)
        off85 = app._render_key(jid, app._render_q_for(_ui_body(speed=0.85)))[0]
        off100 = app._render_key(jid, app._render_q_for(_ui_body(speed=1.0)))[0]
        self.assertNotEqual(off85, off100)
        # pacing forces speed=1.0, so the Off slider does not affect Short
        c85 = app._render_key(jid, app._render_q_for(_ui_body(pacing="comma", speed=0.85)))[0]
        c70 = app._render_key(jid, app._render_q_for(_ui_body(pacing="comma", speed=0.70)))[0]
        self.assertEqual(c85, c70)

    def test_medium_has_pacing_version_in_the_key(self):
        q = app._render_q_for(_ui_body(pacing="medium"))
        self.assertEqual(q.get("pacing"), "medium")
        self.assertIn("pv", q)
        q2 = app._render_q_for(_ui_body(pacing="comma"))
        self.assertNotIn("pv", q2)


class PrepareApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vl-prep-")
        self.jobs = Path(self.tmp)
        self.jid = "0123456789ab"
        d = self.jobs / self.jid
        d.mkdir()
        (d / "vocals.wav").write_bytes(b"RIFF")
        (d / "status.json").write_text(json.dumps({
            "id": self.jid, "stage": "done",
            "segments": [{"text": "bonjour", "words": [{"w": "bonjour", "s": 0, "e": 1}]}],
        }))
        self._jobs_patch = mock.patch.object(app, "JOBS_DIR", self.jobs)
        self._mem_patch = mock.patch.object(app, "JOBS", {})
        self._jobs_patch.start()
        self._mem_patch.start()
        self.client = app.app.test_client()
        self.calls = []
        self.gate = threading.Event()
        self.started = threading.Event()

        def fake_render(job_id, params):
            self.started.set()
            self.gate.wait(timeout=5)
            time.sleep(0.05)
            key, q = app._render_key(job_id, app._render_q_for(params))
            folder = app.JOBS_DIR / job_id
            (folder / f"r_{key}.mp3").write_bytes(b"x")
            (folder / f"r_{key}.json").write_text(json.dumps({"params": q, "file": f"r_{key}.mp3"}))
            self.calls.append(dict(params))
            return {"file": f"r_{key}.mp3", "params": q, "cached": False}

        self._ren_patch = mock.patch.object(app, "render_vocals", side_effect=fake_render)
        self._ren_patch.start()

    def tearDown(self):
        rec = app._live(self.jid)
        self.gate.set()
        if rec:
            rec["thread"].join(timeout=5)
        with app._PREPARE_LOCK:
            app._PREPARE.pop(self.jid, None)
        self._ren_patch.stop()
        self._mem_patch.stop()
        self._jobs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed(self, params):
        key, q = app._render_key(self.jid, app._render_q_for(params))
        d = self.jobs / self.jid
        (d / f"r_{key}.mp3").write_bytes(b"x")
        (d / f"r_{key}.json").write_text(json.dumps({"params": q, "file": f"r_{key}.mp3"}))
        return key

    def _wait_done(self, timeout=8):
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = self.client.get(f"/api/prepare/{self.jid}?gender=male&voice_engine=auto&liaison=1&speed=0.85")
            j = r.get_json()
            if j and j.get("state") in ("done", "error"):
                return j
            time.sleep(0.05)
        self.fail("prepare did not finish: " + json.dumps(j))

    def test_get_reports_cached_ticks(self):
        comma = next(x for x in app.prepare_requests("male", "auto", True, 0.85) if x["id"] == "comma")
        self._seed(comma["params"])
        r = self.client.get(f"/api/prepare/{self.jid}?gender=male&voice_engine=auto&liaison=1&speed=0.85")
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        by = {x["id"]: x for x in j["items"]}
        self.assertTrue(by["comma"]["ready"])
        self.assertFalse(by["off"]["ready"])
        self.assertEqual(j["ready"], 1)
        self.assertEqual(j["total"], 4)
        self.assertEqual(j["state"], "idle")

    def test_all_cached_is_instant_and_skips_render(self):
        for spec in app.prepare_requests("male", "auto", True, 0.85):
            self._seed(spec["params"])
        r = self.client.post(f"/api/prepare/{self.jid}", json={
            "gender": "male", "voice_engine": "auto", "liaison": True, "speed": 0.85})
        j = r.get_json()
        self.assertEqual(j["state"], "done")
        self.assertEqual(j["message"], "✓ All 4 ready")
        self.assertTrue(all(x["ready"] for x in j["items"]))
        self.assertEqual(self.calls, [])

    def test_skips_cached_renders_the_rest_and_survives_reload(self):
        off = next(x for x in app.prepare_requests("male", "auto", True, 0.85) if x["id"] == "off")
        self._seed(off["params"])
        self.gate.clear()
        r = self.client.post(f"/api/prepare/{self.jid}", json={
            "gender": "male", "voice_engine": "auto", "liaison": True, "speed": 0.85})
        j = r.get_json()
        self.assertEqual(j["state"], "running")
        self.assertRegex(j["message"], r"Preparing [1-4]/4…")
        # a second POST does not start another run
        r2 = self.client.post(f"/api/prepare/{self.jid}", json={
            "gender": "male", "voice_engine": "auto", "liaison": True, "speed": 0.85})
        self.assertEqual(r2.get_json()["state"], "running")
        # page reload: GET still shows progress
        g = self.client.get(f"/api/prepare/{self.jid}?gender=male&voice_engine=auto&liaison=1&speed=0.85")
        gj = g.get_json()
        self.assertEqual(gj["state"], "running")
        self.assertRegex(gj["message"], r"Preparing [1-4]/4…")
        by = {x["id"]: x for x in gj["items"]}
        self.assertTrue(by["off"]["ready"])
        self.gate.set()
        done = self._wait_done()
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["message"], "✓ All 4 ready")
        self.assertEqual(done["ready"], 4)
        # only the three missing versions were rendered, with the same bodies a click would send
        ids = []
        expected = {x["id"]: x["params"] for x in app.prepare_requests("male", "auto", True, 0.85)}
        for body in self.calls:
            # identify which choice
            pace = body.get("pacing") or "off"
            ids.append(pace)
            self.assertEqual(body, expected[pace if pace != "off" else "off"] if pace != "off"
                             else expected["off"])
        self.assertEqual(sorted(ids), ["comma", "medium", "stop"])
        # after reload, still all ready
        g2 = self.client.get(f"/api/prepare/{self.jid}?gender=male&voice_engine=auto&liaison=1&speed=0.85")
        self.assertEqual(g2.get_json()["message"], "✓ All 4 ready")

    def test_stale_running_resumes_on_get(self):
        # write a leftover running plan (as if the server was restarted) with Off already done
        specs = app.prepare_requests("male", "auto", True, 0.85)
        off = next(x for x in specs if x["id"] == "off")
        self._seed(off["params"])
        items = []
        for spec in specs:
            key, cached, _q = app._render_cached(self.jid, spec["params"])
            items.append({"id": spec["id"], "label": spec["label"], "params": spec["params"],
                          "status": "ready" if cached else "pending", "ready": cached,
                          "file": f"r_{key}.mp3" if cached else None})
        leftover = {
            "state": "running", "items": items, "total": 4, "done": 1, "ready": 1,
            "gender": "male", "voice_engine": "auto", "liaison": True, "speed": 0.85,
            "sig": ["male", "auto", True, 0.85],
            "message": "Preparing 2/4…",
        }
        (self.jobs / self.jid / "prepare.json").write_text(json.dumps(leftover))
        self.gate.set()  # don't block the resumed worker
        r = self.client.get(f"/api/prepare/{self.jid}?gender=male&voice_engine=auto&liaison=1&speed=0.85")
        self.assertIn(r.get_json()["state"], ("running", "done"))
        done = self._wait_done()
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["ready"], 4)
        self.assertEqual(len(self.calls), 3)


if __name__ == "__main__":
    unittest.main()

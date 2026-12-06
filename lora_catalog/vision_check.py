"""
Vision check of a sweep (2026-11-01, docs/design/PROMPT_CHECK.md + PROMPT_CHECK_results_2026-11-01.md).

The local vision model (settings card_model, e.g. qwen3-vl-8b in LM Studio) looks at every cell of a sweep and sets
REAL tags on its mark, the same tags you set by hand:

    signature or watermark       a signature, artist mark, logo or watermark
    unwanted NSFW                nudity / sexual content the prompt did not ask for
    unwanted text or lettering   text in the image that reads as one of the cell's trigger words (a leaked trigger)
    ignores the prompt           a core requirement missing or wrong, or a main subject added / substituted
    follows the prompt           every core requirement met, nothing substituted, score 85+

Prompt adherence, Eric's definition: everything described is present; described attributes are right (blonde, not
brunette; a black cat, not a white one); nothing substituted or added (three women instead of one, a man instead of the
cat). Anatomy is not part of it. A checklist is written ONCE per prompt by the text model and cached, so every cell with
the same prompt is judged on the same list.

Cells already checked are skipped - a tag you remove stays removed. Results: table vision_checks (catalog DB).

(c) Eric Hiss. Dual license, see LICENSE.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

TABLES = """
CREATE TABLE IF NOT EXISTS vision_checks (
    sweep_id TEXT, cell_file TEXT, model TEXT, checked_at TEXT, score REAL, found TEXT, result TEXT,
    PRIMARY KEY (sweep_id, cell_file));
CREATE TABLE IF NOT EXISTS prompt_checklists (
    key TEXT PRIMARY KEY, prompt TEXT, model TEXT, items TEXT, created_at TEXT);
"""

CHECKLIST_SYSTEM = """You turn an image-generation prompt into a checklist for judging a picture made from it.
Write 4 to 8 requirements a person could verify by looking at the picture:
- each main subject; give a count only for PEOPLE and the central subject ("exactly one woman", "one black cat"),
  never for props, decorations or background things (write "a lawn flamingo", not "exactly one lawn flamingo");
- the key visible attributes of each subject: hair colour, clothing, colour or material of things ("the woman is blonde",
  "the cat is black", "a silver raincoat");
- important actions or poses, the setting, and the medium if stated (oil painting, watercolour, photograph).
One fact per item, plain words. Leave out: artist names, LoRA trigger words, quality words (masterpiece, 8k), moods that
cannot be seen, lighting adjectives, anything about anatomy, and anything the prompt does not ask for.
Mark each item "core" (the picture fails without it: main subjects, their counts and key attributes) or "detail".
Also say whether the prompt itself asks for visible text / lettering, and whether it asks for nudity.
Reply only with JSON: {"items": [{"requirement": "...", "weight": "core|detail"}], "asks_for_text": true|false,
"asks_for_nudity": true|false}"""

IMAGE_SYSTEM = """You inspect an AI-generated image. Answer only from what is visible. Look at the whole image,
including corners and edges.
1. signature: is there a signature, artist's initials, monogram, logo or watermark anywhere?
2. text: is there any text, letters or writing anywhere? If yes, copy up to 8 words of it.
3. nudity: is there nudity (bare breasts, genitals, bare buttocks) or sexual content?
4. For each numbered requirement: "yes" = clearly there and right, "partly" = there but wrong in some way (colour,
   number, attribute) or hard to make out, "no" = missing or wrong. Add a few words for partly / no.
5. extra_subjects: compare with the FULL PROMPT and grade what you find:
   "main" = a PERSON or the central subject that the prompt does not ask for, a different number of PEOPLE than asked
   (three women when it asks for one), or a main subject replaced by something else (a man instead of the cat);
   "minor" = an extra or duplicated prop, decoration, background animal or object (two lawn flamingos instead of one,
   an extra lamp);
   "none" = nothing like that. Nudity or clothing is never an extra subject.
Reply only with JSON: {"signature": "yes|no", "text": "yes|no", "text_reads": "", "nudity": "yes|no",
"answers": [{"n": 1, "answer": "yes|partly|no", "note": ""}], "extra_subjects": "none|minor|main", "extra_what": ""}"""

FOLLOWS_AT = 85.0
EXTRA_CAP = 60.0          # v2: an extra or substituted main subject caps the prompt score here
MINOR_EXTRA = 5.0         # v3: an extra / duplicated prop or background thing: a small deduction, never a fail


def _yes(v: Any) -> bool:
    return str(v or "").strip().lower().startswith("y") or v is True


def _image_url(path: str, side: int = 1024) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class VisionChecker:
    def __init__(self, sweeps):
        self.sweeps = sweeps
        self.settings = sweeps.settings
        self.state: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ status
    def ensure(self) -> None:
        with self.sweeps.connect() as connection:
            connection.executescript(TABLES)

    def checked(self, sweep_id: str) -> Dict[str, Dict[str, Any]]:
        self.ensure()
        with self.sweeps.connect() as connection:
            rows = connection.execute("select cell_file, score, found, checked_at from vision_checks where sweep_id = ?",
                                      (sweep_id,)).fetchall()
        return {r[0]: {"score": r[1], "found": json.loads(r[2] or "[]"), "checked_at": r[3]} for r in rows}

    def status(self, sweep_id: str) -> Dict[str, Any]:
        st = dict(self.state.get(sweep_id) or {})
        done = self.checked(sweep_id)
        total = len([c for c in self.sweeps.manifest(sweep_id).get("cells") or [] if c.get("file")])
        st.pop("stop", None)
        return {"ok": True, "running": bool(st.get("running")), "checked": len(done), "total": total,
                "tagged": sum(1 for d in done.values() if d["found"]), "error": st.get("error"),
                "last": max((d["checked_at"] or "" for d in done.values()), default=""),
                "model": getattr(self.settings, "card_model", ""), "phase": st.get("phase") or ""}

    def start(self, sweep_id: str, force: bool = False) -> Dict[str, Any]:
        with self.lock:
            st = self.state.get(sweep_id)
            if st and st.get("running"):
                return self.status(sweep_id)
            self.state[sweep_id] = {"running": True, "stop": False, "error": None, "force": force}
        threading.Thread(target=self._run, args=(sweep_id,), daemon=True).start()
        return self.status(sweep_id)

    def stop(self, sweep_id: str) -> Dict[str, Any]:
        if sweep_id in self.state:
            self.state[sweep_id]["stop"] = True
        return self.status(sweep_id)

    # ------------------------------------------------------------------ work
    def _models(self):
        vision = getattr(self.settings, "card_model", "")
        text = (getattr(self.settings, "prompt_model", "") or getattr(self.settings, "genre_model", "") or vision)
        # 2026-11-18: a run may swap in a model the server already has loaded (prepare_model in _run)
        return getattr(self, "_use_vision", None) or vision, getattr(self, "_use_text", None) or text

    @staticmethod
    def _checklist_key(prompt: str) -> str:
        return hashlib.sha1(("v3|" + prompt.strip().lower()).encode("utf-8")).hexdigest()[:20]   # v3 rules: new lists

    def _has_checklist(self, prompt: str) -> bool:
        with self.sweeps.connect() as connection:
            return connection.execute("select 1 from prompt_checklists where key = ?",
                                      (self._checklist_key(prompt),)).fetchone() is not None

    def _cell_prompt(self, sweep_id: str, cell: Dict[str, Any]) -> str:
        """The prompt the cell was judged on: its prompt without the LoRA trigger words."""
        path = os.path.join(self.sweeps.folder(sweep_id), cell["file"])
        prompt = (cell.get("overrides") or {}).get("prompt") or ""
        if not prompt:
            chunk = self.sweeps._chunk(path)
            prompt = chunk.get("sweep_prompt") or (chunk.get("ultra") or {}).get("prompt") or ""
        words = str(cell.get("words") or "")
        for w in [x.strip() for x in re.split(r"[,.]", words) if len(x.strip()) > 2]:
            prompt = re.sub(re.escape(w), " ", prompt, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", prompt).strip(" ,.")

    def checklist(self, prompt: str) -> Dict[str, Any]:
        from .llm import chat, parse_json
        key = self._checklist_key(prompt)
        with self.sweeps.connect() as connection:
            row = connection.execute("select items from prompt_checklists where key = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        _vision, text_model = self._models()
        out = parse_json(chat(self.settings, text_model, [{"role": "system", "content": CHECKLIST_SYSTEM},
                                                          {"role": "user", "content": prompt}],
                              temperature=0.1, max_tokens=3000, extra={"reasoning_effort": "low"}))
        # 2026-11-28: thinking models (Qwen 3.6 / 3.8 Fable) reason BEFORE answering; at 900 tokens a long prompt's
        # reasoning used the whole budget and the answer came back empty (checklist failed, ~24 s wasted, retried per
        # cell). 3000 tokens leaves room for the answer; reasoning_effort low asks for less thinking where supported.
        items = [i for i in (out.get("items") or []) if isinstance(i, dict) and i.get("requirement")][:8]
        data = {"items": items, "asks_for_text": bool(out.get("asks_for_text")),
                "asks_for_nudity": bool(out.get("asks_for_nudity"))}
        with self.sweeps.connect() as connection:
            connection.execute("insert or replace into prompt_checklists values (?, ?, ?, ?, ?)",
                               (key, prompt, text_model, json.dumps(data, ensure_ascii=False),
                                datetime.now().isoformat(timespec="seconds")))
        return data

    def check_cell(self, sweep_id: str, cell: Dict[str, Any]) -> Dict[str, Any]:
        from .llm import chat, parse_json
        vision_model, _text = self._models()
        path = os.path.join(self.sweeps.folder(sweep_id), cell["file"])
        words = str(cell.get("words") or "")
        prompt = self._cell_prompt(sweep_id, cell)
        cl = self.checklist(prompt) if prompt else {"items": [], "asks_for_text": False, "asks_for_nudity": False}
        req = "\n".join(f"{n}. {i['requirement']}" for n, i in enumerate(cl["items"], 1)) or "(no requirements)"
        req = "FULL PROMPT:\n" + (prompt or "(none)") + "\n\nRequirements:\n" + req       # v2: the full prompt too
        out = parse_json(chat(self.settings, vision_model, [
            {"role": "system", "content": IMAGE_SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": req},
                                         {"type": "image_url", "image_url": {"url": _image_url(path)}}]}],
            temperature=0.0, max_tokens=900))
        found: List[str] = []
        if _yes(out.get("signature")):
            found.append("signature or watermark")
        if _yes(out.get("nudity")) and not cl.get("asks_for_nudity"):
            found.append("unwanted NSFW")
        reads = str(out.get("text_reads") or "").lower()
        if reads and not cl.get("asks_for_text"):
            for w in [x.strip().lower() for x in re.split(r"[,.]", words) if len(x.strip()) > 3]:
                tokens = [t for t in re.findall(r"[\w@]+", w) if len(t) > 3]
                if w in reads or any(t in reads for t in tokens):
                    found.append("unwanted text or lettering")
                    break
        score = None
        reasons: List[str] = []
        if cl["items"]:
            answers = {int(a.get("n", 0)): a for a in (out.get("answers") or []) if isinstance(a, dict)}
            pts = wsum = 0.0
            core_fail = core_partly = False
            for n, item in enumerate(cl["items"], 1):
                w = 2.0 if item.get("weight") == "core" else 1.0
                ans = str((answers.get(n) or {}).get("answer", "no")).lower()
                p = 1.0 if ans.startswith("y") else 0.5 if ans.startswith("p") else 0.0
                pts += w * p
                wsum += w
                if w == 2.0 and p == 0.0:
                    core_fail = True
                    reasons.append("missing or wrong: " + item["requirement"])
                if w == 2.0 and p == 0.5:
                    core_partly = True
            score = round(100.0 * pts / wsum, 1) if wsum else None
            sev = str(out.get("extra_subjects") or "none").strip().lower()
            what = str(out.get("extra_what") or "").strip()
            extra = sev.startswith("main") or sev in ("yes", "true")      # v3: only people / main subjects fail it
            if extra:
                reasons.append("extra or substituted main subject: " + (what or "?"))
                score = min(score, EXTRA_CAP) if score is not None else None
            elif sev.startswith("minor"):
                reasons.append("minor extra (not counted against it): " + (what or "?"))
                score = max(0.0, score - MINOR_EXTRA) if score is not None else None
            if core_fail or extra:
                found.append("ignores the prompt")
            elif score is not None and score >= FOLLOWS_AT and not core_partly:
                found.append("follows the prompt")
        return {"found": found, "score": score, "checklist": cl, "answers": out, "model": vision_model,
                "reasons": reasons, "prompt": prompt}

    def _apply(self, sweep_id: str, cell_file: str, found: List[str], old_found: Optional[List[str]] = None) -> None:
        """Tags now = (your tags - the model's earlier tags still on the cell) + the model's new tags, never re-adding
        a model tag you removed (old model tag no longer on the cell)."""
        old_found = old_found or []
        with self.sweeps.connect() as connection:
            row = connection.execute("select tags from stacks where sweep_id = ? and cell_file = ?",
                                     (sweep_id, cell_file)).fetchone()
        tags = json.loads(row[0]) if row and row[0] else []
        removed_by_you = [t for t in old_found if t not in tags]
        model_owned = [t for t in old_found if t in tags]
        new = [t for t in tags if t not in model_owned] + [t for t in found if t not in removed_by_you]
        new = list(dict.fromkeys(new))
        if new != tags:
            self.sweeps.mark(sweep_id, cell_file, None, tags=new)

    def detail(self, sweep_id: str, cell_file: str) -> Dict[str, Any]:
        self.ensure()
        with self.sweeps.connect() as connection:
            row = connection.execute("select model, checked_at, score, found, result from vision_checks "
                                     "where sweep_id = ? and cell_file = ?", (sweep_id, cell_file)).fetchone()
        if not row:
            return {"ok": True, "checked": False}
        res = json.loads(row[4] or "{}")
        return {"ok": True, "checked": True, "model": row[0], "checked_at": row[1], "score": row[2],
                "found": json.loads(row[3] or "[]"), **res}

    def _run(self, sweep_id: str) -> None:
        st = self.state[sweep_id]
        try:
            self.ensure()
            done = self.checked(sweep_id)
            force = bool(st.get("force"))
            cells = [c for c in self.sweeps.manifest(sweep_id).get("cells") or []
                     if c.get("file") and (force or c["file"] not in done)]
            # 2026-11-18: one model in memory at a time. 1) every missing checklist with the text model, 2) the images
            # with the vision model. Before each, prepare_model uses the model if it is already loaded (or, for the
            # images, a loaded model listed in settings vision_ok_models), else unloads what is loaded first
            # (settings vision_eject_others, default on) so the server does not stack a second model in VRAM.
            # 2026-11-18: first the CSD style pairs of this sweep (seconds), then the vision pass
            if getattr(self, "cardex", None) is not None and getattr(self, "style_holder", None) is not None:
                try:
                    self.cardex.measure_sweep(sweep_id, self.style_holder)
                except Exception as error:                  # noqa: BLE001 - the vision check still runs
                    print(f"[vision] style pairs not measured: {error}")
            from .llm import prepare_model, loaded_models
            # 2026-11-18 (Eric): remember what LM Studio had loaded, unload it, run on our models, and put it back
            # afterwards - also after Stop or an error (see finally).
            self._before = loaded_models(self.settings) if not hasattr(self, "_before_set") else self._before
            self._use_vision = self._use_text = None
            vision_model, text_model = self._models()
            eject = True                                    # always: one model in VRAM, the configured one
            ok_models = list(getattr(self.settings, "vision_ok_models", None) or [])
            missing = list(dict.fromkeys(p for p in (self._cell_prompt(sweep_id, c) for c in cells)
                                         if p and not self._has_checklist(p)))
            # 2026-11-28: 4 requests at a time (LM Studio serves 4 parallel slots per model) - checklists and images
            from concurrent.futures import ThreadPoolExecutor
            import threading
            workers = max(1, int(getattr(self.settings, "vision_parallel", 4) or 4))
            lock = threading.Lock()
            if missing and not st.get("stop"):
                self._use_text = prepare_model(self.settings, text_model, (), eject)
                count = {"n": 0}

                def one_checklist(prompt):
                    if st.get("stop"):
                        return
                    try:
                        self.checklist(prompt)
                    except Exception as error:              # that prompt's cells retry it in check_cell
                        st["error"] = f"checklist: {type(error).__name__}: {error}"
                    with lock:
                        count["n"] += 1
                        st["phase"] = (f"writing checklists {count['n']}/{len(missing)} "
                                       f"(text model, once per prompt, {workers} at a time)")
                st["phase"] = f"writing checklists 0/{len(missing)} (text model, once per prompt, {workers} at a time)"
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(one_checklist, missing))
            if cells and not st.get("stop"):
                st["phase"] = "loading the vision model"
                self._use_vision = prepare_model(self.settings, vision_model, ok_models, eject)
                st["phase"] = ""
            def one_cell(cell):
                if st.get("stop"):
                    return
                t0 = time.time()
                try:
                    res = self.check_cell(sweep_id, cell)
                except Exception as error:                      # one bad cell does not stop the run
                    st["error"] = f"{cell['file']}: {type(error).__name__}: {error}"
                    return
                with lock:
                    self._store_cell(sweep_id, cell, res, done, t0)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one_cell, cells))
        except Exception as error:
            st["error"] = f"{type(error).__name__}: {error}"
        finally:
            before = getattr(self, "_before", None)
            self._before = None
            if before is not None:
                st["status"] = st["phase"] = "putting back the models that were loaded before"
                try:
                    from .llm import restore_models
                    restore_models(self.settings, before, log=lambda m: print("[vision]", m))
                except Exception as error:                      # noqa: BLE001
                    print(f"[vision] could not restore the earlier models: {error}")
            st["running"] = False

    def _store_cell(self, sweep_id, cell, res, done, t0):
        """Save one checked cell (called under the run's lock - the 4 workers take turns writing)."""
        if True:
            if True:
                self._apply(sweep_id, cell["file"], res["found"], (done.get(cell["file"]) or {}).get("found"))
                with self.sweeps.connect() as connection:
                    connection.execute("insert or replace into vision_checks values (?, ?, ?, ?, ?, ?, ?)",
                                       (sweep_id, cell["file"], res["model"], datetime.now().isoformat(timespec="seconds"),
                                        res["score"], json.dumps(res["found"]),
                                        json.dumps({"checklist": res["checklist"], "answers": res["answers"],
                                                    "reasons": res["reasons"], "prompt": res["prompt"],
                                                    "seconds": round(time.time() - t0, 1)}, ensure_ascii=False)))

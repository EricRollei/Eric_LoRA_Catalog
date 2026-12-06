"""Your sweep images on LoRA cards (2026-11-17).

From the Sweeps page you can add a one-LoRA cell to that LoRA's card. When the sweep has a no-LoRA reference cell
with the same prompt, seed, checkpoint and other settings, the pair is kept: reference + LoRA image. The card editor
shows them under "Your examples". Later steps use the pairs to measure each LoRA's style shift (CSD) and to let the
card writer describe what the LoRA changes.

Copies (JPEG, at most 1536 px) live next to the catalog database in _card_examples/<lora>/ - outside any repository,
so your images and prompts stay private. Table: card_examples."""
import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

TABLE = """
CREATE TABLE IF NOT EXISTS card_examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT, lora_path TEXT, sha256 TEXT, lora_name TEXT, sweep_id TEXT,
    cell_file TEXT, ref_file TEXT, image_rel TEXT, ref_rel TEXT, checkpoint TEXT, prompt TEXT, seed INTEGER,
    weights TEXT, stars INTEGER, main INTEGER DEFAULT 0, added_at TEXT, UNIQUE (sweep_id, cell_file));
CREATE INDEX IF NOT EXISTS card_examples_sha ON card_examples(sha256);
CREATE INDEX IF NOT EXISTS card_examples_path ON card_examples(lora_path);
CREATE TABLE IF NOT EXISTS sweep_style_pairs (
    sweep_id TEXT, cell_file TEXT, ref_file TEXT, lora_path TEXT, sha256 TEXT, lora_name TEXT, weight REAL,
    checkpoint TEXT, ref_vec BLOB, lora_vec BLOB, measured_at TEXT, PRIMARY KEY (sweep_id, cell_file));
CREATE INDEX IF NOT EXISTS sweep_style_pairs_sha ON sweep_style_pairs(sha256);
CREATE TABLE IF NOT EXISTS sweep_style_done (sweep_id TEXT PRIMARY KEY, cells INTEGER, pairs INTEGER, measured_at TEXT);
"""
import threading
_MEASURE_LOCK = threading.Lock()          # one CSD measuring job at a time (sweep opens, vision check, backfill)
MAX_SIDE = 1536
# override keys that name the LoRA itself - everything else must match for a cell to be the LoRA cell's reference
LORA_KEYS = {"lora_stack", "lora_file", "lora_strength", "lora_mult", "lora_baseline", "lora_target", "trigger_join"}


class CardExamples:
    def __init__(self, settings, sweeps):
        self.settings = settings
        self.sweeps = sweeps
        self.root = os.path.join(os.path.dirname(os.path.abspath(settings.catalog_path)), "_card_examples")
        with self.connect() as connection:
            connection.executescript(TABLE)
            have = {r[1] for r in connection.execute("pragma table_info(card_examples)")}
            for name, kind in (("lora_vec", "BLOB"), ("ref_vec", "BLOB"),      # CSD style vectors (phase 2)
                               ("effect_note", "TEXT"), ("effect_model", "TEXT")):   # pair descriptions (phase 3)
                if name not in have:
                    connection.execute(f"alter table card_examples add column {name} {kind}")

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.settings.catalog_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    # -- adding -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _settings_key(cell: Dict[str, Any]) -> str:
        over = {k: v for k, v in (cell.get("overrides") or {}).items() if k not in LORA_KEYS}
        return json.dumps({"o": over, "seed": cell.get("seed")}, sort_keys=True, default=str)

    def _reference(self, cells: List[Dict[str, Any]], cell: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        key = self._settings_key(cell)
        for other in cells:
            if other is cell or not other.get("file") or other.get("error"):
                continue
            if (other.get("overrides") or {}).get("lora_baseline") and self._settings_key(other) == key:
                return other
        return None

    def _copy(self, source: str, folder: str, name: str) -> str:
        from PIL import Image
        os.makedirs(folder, exist_ok=True)
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        target = os.path.join(folder, name)
        image.save(target, format="JPEG", quality=92)
        return os.path.relpath(target, self.root)

    def add(self, sweep_id: str, file_name: str, holder=None) -> Dict[str, Any]:
        manifest = self.sweeps.manifest(sweep_id)
        cells = manifest.get("cells") or []
        cell = next((c for c in cells if c.get("file") == file_name), None)
        if cell is None or cell.get("error"):
            return {"ok": False, "error": "no such cell"}
        folder = self.sweeps.folder(sweep_id)
        chunk = self.sweeps._chunk(os.path.join(folder, file_name))
        swept = [e for e in (chunk.get("lora") or []) if str(e.get("adapter_name", "")).startswith("sweep_")]
        if len(swept) != 1:
            return {"ok": False, "error": f"only one-LoRA cells go on a card (this cell has {len(swept)} swept LoRAs)"}
        entry = swept[0]
        with self.connect() as connection:
            facts = self.sweeps._lora_facts(connection, str(entry.get("path") or ""))
            try:
                row = connection.execute("select stars from stacks where sweep_id = ? and cell_file = ?",
                                         (sweep_id, file_name)).fetchone()
                stars = row["stars"] if row else None
            except sqlite3.Error:
                stars = None
        sha = facts.get("sha256")
        sub = sha[:16] if sha else re.sub(r"[^\w.-]+", "_", facts.get("name") or "lora")[:60]
        dest = os.path.join(self.root, sub)
        stem = f"{sweep_id}__{os.path.splitext(file_name)[0]}"
        ref = self._reference(cells, cell)
        image_rel = self._copy(os.path.join(folder, file_name), dest, stem + ".jpg")
        ref_rel = self._copy(os.path.join(folder, ref["file"]), dest, stem + "__ref.jpg") if ref else None
        weights = [entry.get("weight_s1", entry.get("strength")), entry.get("weight_s2", entry.get("strength")),
                   entry.get("weight_s3", entry.get("strength"))]
        over = cell.get("overrides") or {}
        ultra = chunk.get("ultra") or {}
        prompt = over.get("prompt") or chunk.get("sweep_prompt") or ultra.get("prompt") or \
            (manifest.get("base") or {}).get("prompt") or ""
        checkpoint = str(over.get("checkpoint") or manifest.get("checkpoint") or "")
        with self.connect() as connection:
            connection.execute("""
                insert into card_examples (lora_path, sha256, lora_name, sweep_id, cell_file, ref_file, image_rel,
                    ref_rel, checkpoint, prompt, seed, weights, stars, main, added_at)
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                on conflict (sweep_id, cell_file) do update set ref_file = excluded.ref_file,
                    image_rel = excluded.image_rel, ref_rel = excluded.ref_rel, stars = excluded.stars""",
                (facts.get("path") or entry.get("path"), sha, facts.get("name"), sweep_id, file_name,
                 ref["file"] if ref else None, image_rel, ref_rel, checkpoint, prompt, cell.get("seed"),
                 json.dumps([float(w) if w is not None else None for w in weights]), stars,
                 datetime.now().isoformat(timespec="seconds")))
        measured = False
        if ref and holder is not None:
            try:
                with self.connect() as connection:
                    new_id = connection.execute("select id from card_examples where sweep_id = ? and cell_file = ?",
                                                (sweep_id, file_name)).fetchone()[0]
                measured = self.measure([new_id], holder) > 0
            except Exception as error:          # noqa: BLE001 - the pair is saved; the style shift can come later
                print(f"[card_examples] style shift not measured now: {error}")
        return {"ok": True, "lora": facts.get("name"), "pair": bool(ref), "measured": measured}

    # -- style shift (CSD, 2026-11-17 phase 2) ----------------------------------------------------------------------
    # Each pair = the same prompt, seed and checkpoint with and without the LoRA, so the subject cancels out:
    #   shift     = 1 - cos(with, without)          how far the LoRA moves the look (strength at that weight)
    #   direction = normalised (with - without)     WHAT it does to the look
    # Per LoRA: the mean direction (its "style direction"), and consistency = how closely each pair's direction
    # follows that mean (1 = the same push on every prompt). Not a quality score: Eric's Nov 2 test showed the
    # shift size does not track his stars.
    def measure(self, ids, holder) -> int:
        from PIL import Image
        from .style import pack
        done = 0
        with self.connect() as connection:
            rows = connection.execute(
                f"select id, image_rel, ref_rel from card_examples where id in ({','.join('?' * len(ids))}) "
                "and ref_rel is not null", [int(i) for i in ids]).fetchall()
        for row in rows:
            with Image.open(os.path.join(self.root, row["ref_rel"])) as a, \
                    Image.open(os.path.join(self.root, row["image_rel"])) as b:
                ref_vec, lora_vec = holder.embed_images([a.convert("RGB"), b.convert("RGB")])
            with self.connect() as connection:
                connection.execute("update card_examples set ref_vec = ?, lora_vec = ? where id = ?",
                                   (pack(ref_vec), pack(lora_vec), row["id"]))
            done += 1
        return done

    def unmeasured(self, path: str) -> list:
        sha = self._sha(path)
        with self.connect() as connection:
            return [r[0] for r in connection.execute(
                "select id from card_examples where (lora_path = ? or (? != '' and lower(sha256) = ?)) "
                "and ref_rel is not null and lora_vec is null", (path, sha, sha))]

    def _sha(self, path: str) -> str:
        with self.connect() as connection:
            row = connection.execute("select sha256 from loras where path = ?", (path,)).fetchone()
        return (row["sha256"] or "").lower() if row else ""

    @staticmethod
    def _norm(v):
        import math
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def _directions(self) -> dict:
        """{lora key: [name, path, [(id, shift, direction, yours) ...]]} for every LoRA with measured pairs: your card
        pairs (id = example id, yours True) plus every single-LoRA sweep pair (id None) - a sweep cell that is also on
        the card counts once, as yours (2026-11-18)."""
        from .style import unpack
        out = {}
        with self.connect() as connection:
            mine = connection.execute("select id, lora_path, sha256, lora_name, lora_vec, ref_vec, sweep_id, cell_file "
                                      "from card_examples where lora_vec is not null and ref_vec is not null").fetchall()
            swept = connection.execute("select sweep_id, cell_file, lora_path, sha256, lora_name, lora_vec, ref_vec "
                                       "from sweep_style_pairs").fetchall()
        taken = {(r["sweep_id"], r["cell_file"]) for r in mine}

        def add(r, ident, yours):
            a, b = self._norm(unpack(r["ref_vec"])), self._norm(unpack(r["lora_vec"]))
            shift = 1.0 - sum(x * y for x, y in zip(a, b))
            direction = self._norm([y - x for x, y in zip(a, b)])
            key = (r["sha256"] or r["lora_path"] or "").lower()
            out.setdefault(key, [r["lora_name"], r["lora_path"], []])[2].append((ident, shift, direction, yours))
        for r in mine:
            add(r, r["id"], True)
        for r in swept:
            if (r["sweep_id"], r["cell_file"]) not in taken:
                add(r, None, False)
        return out

    # -- every single-LoRA pair of a sweep (2026-11-18) ----------------------------------------------------------------
    def measure_sweep(self, sweep_id: str, holder, log=print) -> int:
        """CSD-embed every one-LoRA cell of the sweep that has a matching no-LoRA reference (same prompt, seed,
        checkpoint and other settings) and store the pair. Stack cells are skipped. A sweep is done once (redone only
        if its cell count changes). Returns the number of new pairs."""
        from PIL import Image
        from .style import pack
        manifest = self.sweeps.manifest(sweep_id)
        cells = [c for c in (manifest.get("cells") or []) if c.get("file") and not c.get("error")]
        with self.connect() as connection:
            row = connection.execute("select cells from sweep_style_done where sweep_id = ?", (sweep_id,)).fetchone()
            if row and int(row["cells"] or 0) == len(cells):
                return 0
            have = {r[0] for r in connection.execute("select cell_file from sweep_style_pairs where sweep_id = ?",
                                                    (sweep_id,))}
        folder = self.sweeps.folder(sweep_id)
        todo = []
        for cell in cells:
            if cell["file"] in have or (cell.get("overrides") or {}).get("lora_baseline"):
                continue
            ref = self._reference(cells, cell)
            if not ref:
                continue
            swept = [e for e in (self.sweeps._chunk(os.path.join(folder, cell["file"])).get("lora") or [])
                     if str(e.get("adapter_name", "")).startswith("sweep_")]
            if len(swept) == 1:
                todo.append((cell, ref, swept[0]))
        added = 0
        if todo:
            refs: Dict[str, Any] = {}
            facts_cache: Dict[str, Dict[str, Any]] = {}
            with _MEASURE_LOCK:
                for cell, ref, entry in todo:
                    try:
                        if ref["file"] not in refs:
                            with Image.open(os.path.join(folder, ref["file"])) as im:
                                refs[ref["file"]] = holder.embed_images([im.convert("RGB")])[0]
                        with Image.open(os.path.join(folder, cell["file"])) as im:
                            lora_vec = holder.embed_images([im.convert("RGB")])[0]
                    except Exception as error:          # noqa: BLE001 - a broken image is skipped
                        log(f"[card_examples] {sweep_id}/{cell['file']}: {type(error).__name__}: {error}")
                        continue
                    path = str(entry.get("path") or "")
                    if path not in facts_cache:
                        with self.connect() as connection:
                            facts_cache[path] = self.sweeps._lora_facts(connection, path)
                    facts = facts_cache[path]
                    weight = entry.get("weight_s1", entry.get("strength"))
                    over = cell.get("overrides") or {}
                    with self.connect() as connection:
                        connection.execute(
                            "insert or replace into sweep_style_pairs values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (sweep_id, cell["file"], ref["file"], facts.get("path") or path, facts.get("sha256"),
                             facts.get("name"), float(weight) if weight is not None else None,
                             str(over.get("checkpoint") or manifest.get("checkpoint") or ""),
                             pack(refs[ref["file"]]), pack(lora_vec), datetime.now().isoformat(timespec="seconds")))
                    added += 1
        with self.connect() as connection:
            total = connection.execute("select count(*) from sweep_style_pairs where sweep_id = ?",
                                       (sweep_id,)).fetchone()[0]
            connection.execute("insert or replace into sweep_style_done values (?, ?, ?, ?)",
                               (sweep_id, len(cells), total, datetime.now().isoformat(timespec="seconds")))
        if added:
            log(f"[card_examples] {sweep_id}: {added} single-LoRA pair(s) measured (CSD)")
        return added

    _BUSY: set = set()

    def measure_sweep_async(self, sweep_id: str, holder) -> None:
        """Measure in the background (opening a sweep must not wait). Ignored while the same sweep is running."""
        if not sweep_id or sweep_id in self._BUSY:
            return
        self._BUSY.add(sweep_id)

        def work():
            try:
                self.measure_sweep(sweep_id, holder)
            except Exception as error:                  # noqa: BLE001
                print(f"[card_examples] measuring {sweep_id} failed: {type(error).__name__}: {error}")
            finally:
                self._BUSY.discard(sweep_id)
        threading.Thread(target=work, daemon=True).start()

    def style_summary(self, path: str) -> Dict[str, Any]:
        allx = self._directions()
        key = self._sha(path) or path.lower()
        mine = allx.get(key) or next((v for v in allx.values() if v[1] == path), None)
        if not mine:
            return {"n": 0}
        pairs = mine[2]
        mean = self._norm([sum(col) for col in zip(*[d for _i, _s, d, _y in pairs])])
        consistency = (sum(sum(x * y for x, y in zip(d, mean)) for _i, _s, d, _y in pairs) / len(pairs)) \
            if len(pairs) > 1 else None
        similar = []
        for other_key, (name, other_path, other_pairs) in allx.items():
            if other_key == key or other_path == path:
                continue
            om = self._norm([sum(col) for col in zip(*[d for _i, _s, d, _y in other_pairs])])
            similar.append((sum(x * y for x, y in zip(mean, om)), name, other_path, len(other_pairs)))
        similar.sort(reverse=True)
        return {"n": len(pairs), "n_yours": sum(1 for p in pairs if p[3]), "n_sweep": sum(1 for p in pairs if not p[3]),
                "shift": round(sum(s for _i, s, _d, _y in pairs) / len(pairs), 3),
                "consistency": round(consistency, 2) if consistency is not None else None,
                "per_example": {i: round(s, 3) for i, s, _d, _y in pairs if i is not None},
                "similar": [{"name": n, "path": p, "score": round(c, 2), "n": k} for c, n, p, k in similar[:6]]}

    # -- what the LoRA changes, in words (2026-11-18, phase 3) ------------------------------------------------------
    # The vision model (settings card_model) sees the reference and the LoRA image of a pair - same prompt, seed and
    # checkpoint - and says what the LoRA changed in the LOOK, not the subject. One or two sentences per pair, shown
    # under the pair; you decide whether any of it goes into the card's effect text.
    PAIR_SYSTEM = ("You compare two AI-generated images made from the same prompt, seed and model. Image A is without "
                   "a style add-on, image B is with it. Describe only how B's LOOK differs from A: rendering and "
                   "medium, linework, brushwork or texture, colour palette and saturation, lighting and contrast, "
                   "detail level, mood. Ignore small changes of pose or composition unless they are large. Plain "
                   "words, one or two sentences, no praise, no preamble. Reply only with JSON: {\"changes\": \"...\"}")

    def undescribed(self, path: str) -> list:
        sha = self._sha(path)
        with self.connect() as connection:
            return [r[0] for r in connection.execute(
                "select id from card_examples where (lora_path = ? or (? != '' and lower(sha256) = ?)) "
                "and ref_rel is not null and (effect_note is null or effect_note = '')", (path, sha, sha))]

    def describe(self, ids) -> Dict[str, Any]:
        from .llm import chat, parse_json, prepare_model, loaded_models, restore_models
        from .vision_check import _image_url
        if not ids:
            return {"ok": True, "described": 0}
        # 2026-11-19 (Eric): like the vision check - note what LM Studio has loaded, unload it, describe with the
        # configured vision model, then put the earlier models back (also after an error)
        before = loaded_models(self.settings)
        try:
            model = prepare_model(self.settings, getattr(self.settings, "card_model", ""), (), True)
            return self._describe_with(ids, model, chat, parse_json, _image_url)
        finally:
            # in the background, so the card shows the descriptions without waiting for a big model to reload
            threading.Thread(target=restore_models, args=(self.settings, before),
                             kwargs={"log": lambda m: print("[card_examples]", m)}, daemon=True).start()

    def _describe_with(self, ids, model, chat, parse_json, _image_url) -> Dict[str, Any]:
        with self.connect() as connection:
            rows = connection.execute(
                f"select id, image_rel, ref_rel from card_examples where id in ({','.join('?' * len(ids))}) "
                "and ref_rel is not null", [int(i) for i in ids]).fetchall()
        done, errors = 0, []
        for row in rows:
            try:
                out = parse_json(chat(self.settings, model, [
                    {"role": "system", "content": self.PAIR_SYSTEM},
                    {"role": "user", "content": [
                        {"type": "text", "text": "Image A (without):"},
                        {"type": "image_url", "image_url": {"url": _image_url(os.path.join(self.root, row["ref_rel"]))}},
                        {"type": "text", "text": "Image B (with):"},
                        {"type": "image_url", "image_url": {"url": _image_url(os.path.join(self.root, row["image_rel"]))}}]}],
                    temperature=0.1, max_tokens=400))
                text = str(out.get("changes") or "").strip()
            except Exception as error:                  # noqa: BLE001 - one bad answer does not stop the rest
                errors.append(f"{type(error).__name__}: {error}")
                continue
            if text:
                with self.connect() as connection:
                    connection.execute("update card_examples set effect_note = ?, effect_model = ? where id = ?",
                                       (text, model, row["id"]))
                done += 1
        return {"ok": True, "described": done, "errors": errors[:3]}

    # -- reading / editing ------------------------------------------------------------------------------------------
    def on_card(self, sweep_id: str) -> set:
        try:
            with self.connect() as connection:
                return {r[0] for r in connection.execute("select cell_file from card_examples where sweep_id = ?",
                                                         (sweep_id,))}
        except sqlite3.Error:
            return set()

    def for_card(self, path: str) -> List[Dict[str, Any]]:
        with self.connect() as connection:
            row = connection.execute("select sha256 from loras where path = ?", (path,)).fetchone()
            sha = (row["sha256"] or "").lower() if row else ""
            rows = connection.execute(
                "select * from card_examples where lora_path = ? or (? != '' and lower(sha256) = ?) "
                "order by main desc, coalesce(stars, 0) desc, added_at desc", (path, sha, sha)).fetchall()
        out = []
        for r in rows:
            out.append({"id": r["id"], "pair": bool(r["ref_rel"]), "checkpoint": r["checkpoint"] or "",
                        "prompt": r["prompt"] or "", "seed": r["seed"], "stars": r["stars"], "main": bool(r["main"]),
                        "weights": json.loads(r["weights"] or "[]"), "sweep_id": r["sweep_id"],
                        "added": r["added_at"], "effect": r["effect_note"] or ""})
        return out

    def remove(self, example_id: int) -> Dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute("select image_rel, ref_rel from card_examples where id = ?",
                                     (int(example_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": "no such example"}
            connection.execute("delete from card_examples where id = ?", (int(example_id),))
        for rel in (row["image_rel"], row["ref_rel"]):
            if rel:
                try:
                    os.remove(os.path.join(self.root, rel))
                except OSError:
                    pass
        return {"ok": True}

    def set_main(self, example_id: int) -> Dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute("select lora_path, sha256, main from card_examples where id = ?",
                                     (int(example_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": "no such example"}
            connection.execute("update card_examples set main = 0 where lora_path = ? or (sha256 is not null "
                               "and sha256 = ?)", (row["lora_path"], row["sha256"]))
            if not row["main"]:                         # clicking the main one again just un-marks it
                connection.execute("update card_examples set main = 1 where id = ?", (int(example_id),))
        return {"ok": True}

    def image(self, example_id: int, which: str, side: int) -> Optional[bytes]:
        with self.connect() as connection:
            row = connection.execute("select image_rel, ref_rel from card_examples where id = ?",
                                     (int(example_id),)).fetchone()
        rel = (row["ref_rel"] if which == "ref" else row["image_rel"]) if row else None
        if not rel:
            return None
        path = os.path.normpath(os.path.join(self.root, rel))
        if not path.startswith(os.path.normpath(self.root)) or not os.path.isfile(path):
            return None
        if not side:
            with open(path, "rb") as handle:
                return handle.read()
        import io
        from PIL import Image
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()

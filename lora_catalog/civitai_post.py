"""Post a sweep image to Civitai (2026-11-20).

From the Sweeps page's zoom view: the cell's image - or, when the sweep has its no-LoRA reference, the pair
(reference first, then the LoRA image) - is uploaded and a post is created as a DRAFT on civitai.com (you check title,
rating and tags there and publish), linked to the LoRA's model version so it shows on the LoRA's page. Optionally a
review of the LoRA (your stars, recommended, text) is left on its Civitai page in the same action.

The images carry standard generation metadata (A1111 'parameters') so Civitai lists the resources used - the checkpoint
and the LoRA with its weight - and credits them. The prompt is left out unless you tick "include prompt".

Uses Civitai's platform MCP server (https://mcp.civitai.com/mcp, JSON-RPC over HTTPS) with your Civitai API key
(settings civitai_api_key; posting needs a key with the MediaWrite scope - a full-access personal key has it).
Posts made are recorded in table civitai_posts.
"""
import base64
import io
import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

MCP_URL = "https://mcp.civitai.com/mcp"
MAX_BYTES = 9_500_000                    # the server caps uploads at 10 MB


class CivitaiError(RuntimeError):
    pass


class CivitaiPoster:
    def __init__(self, settings, sweeps, cardex):
        self.settings, self.sweeps, self.cardex = settings, sweeps, cardex
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS civitai_posts (sweep_id TEXT, cell_file TEXT, post_id INTEGER,
                url TEXT, review_id INTEGER, published INTEGER, created TEXT, PRIMARY KEY (sweep_id, cell_file, post_id))""")

    def _db(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.settings.catalog_path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    def _key(self) -> str:
        # civitai_key is a method on Settings (reads the key from your Civitai tool's settings file) - call it
        for name in ("civitai_api_key", "civitai_key"):
            v = getattr(self.settings, name, "")
            v = v() if callable(v) else v
            if v:
                return str(v).strip()
        return ""

    # -- MCP call ------------------------------------------------------------------------------------------------------
    def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        import requests
        if not self._key():
            raise CivitaiError("no Civitai API key in settings (civitai_api_key)")
        r = requests.post(MCP_URL, timeout=180, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                                      "params": {"name": name, "arguments": args}},
                          headers={"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json",
                                   "Accept": "application/json, text/event-stream"})
        body = r.text
        if "data:" in body[:200]:
            body = "\n".join(l[5:].strip() for l in body.splitlines() if l.startswith("data:"))
        try:
            msg = json.loads(body)
        except ValueError:
            raise CivitaiError(f"{name}: HTTP {r.status_code}: {body[:300]}")
        if msg.get("error"):
            raise CivitaiError(f"{name}: {msg['error'].get('message') or msg['error']}")
        res = msg.get("result") or {}
        out = res.get("structuredContent")
        if out is None:
            text = "".join(c.get("text", "") for c in res.get("content") or [] if isinstance(c, dict))
            try:
                out = json.loads(text)
            except ValueError:
                out = {"text": text}
        if res.get("isError") or (isinstance(out, dict) and out.get("ok") is False):
            raise CivitaiError(f"{name}: {(out or {}).get('error') or out}")
        return out if isinstance(out, dict) else {"value": out}

    # -- what would be posted --------------------------------------------------------------------------------------------
    @staticmethod
    def _version_from_path(path: str) -> Optional[int]:
        parts = [x for x in str(path or "").replace("\\", "/").split("/") if x]
        lead = [m.group(1) for m in (re.match(r"(\d{6,})[-_]", x) for x in parts) if m]
        return int(lead[-1]) if lead else None

    def _ids_from_name(self, path: str) -> Dict[str, Any]:
        """Civitai downloads are named {versionId}_file (folders {modelId}-Name / {versionId}-Version): take the version
        id from the name and ask Civitai's public API for its model id. {} if that fails."""
        import requests
        vid = self._version_from_path(path)
        if not vid:
            return {}
        try:
            r = requests.get(f"https://civitai.com/api/v1/model-versions/{vid}", timeout=20)
            mid = (r.json() or {}).get("modelId") if r.ok else None
        except Exception:
            mid = None
        return {"version_id": vid, "model_id": mid, "ids_from": "file name"} if mid else {}

    def add_links(self, cells: List[Dict[str, Any]]) -> None:
        """civitai_url on every one-LoRA cell (2026-11-20, the Sweeps page links the LoRA's name): the catalog's ids,
        else the ids in the file path ({modelId}-Name / {versionId}_file). civitai.red, opens in a new tab."""
        cache: Dict[str, str] = {}
        with self._db() as c:
            for cell in cells:
                stack = str(cell.get("stack") or "")
                if cell.get("kind") != "single" or not stack:
                    continue
                if stack not in cache:
                    url = ""
                    try:
                        facts = self.sweeps._lora_facts(c, stack)
                        row = c.execute("select civitai_model_id, civitai_version_id from loras where path = ?",
                                        (facts.get("path"),)).fetchone()
                        mid, vid = (row["civitai_model_id"], row["civitai_version_id"]) if row else (None, None)
                    except Exception:
                        mid = vid = None
                    if not mid:
                        parts = [x for x in stack.replace("\\", "/").split("/") if x]
                        lead = [m.group(1) for m in (re.match(r"(\d{5,})[-_]", x) for x in parts) if m]
                        if len(lead) >= 2:
                            mid, vid = lead[0], lead[-1]
                    if mid:
                        url = f"https://civitai.red/models/{mid}" + (f"?modelVersionId={vid}" if vid else "")
                    cache[stack] = url
                if cache[stack]:
                    cell["civitai_url"] = cache[stack]

    def info(self, sweep_id: str, file_name: str) -> Dict[str, Any]:
        manifest = self.sweeps.manifest(sweep_id)
        cells = manifest.get("cells") or []
        cell = next((c for c in cells if c.get("file") == file_name), None)
        if not cell:
            raise CivitaiError("no such cell")
        folder = self.sweeps.folder(sweep_id)
        chunk = self.sweeps._chunk(os.path.join(folder, file_name))
        swept = [e for e in (chunk.get("lora") or []) if str(e.get("adapter_name", "")).startswith("sweep_")]
        lora = None
        if len(swept) == 1:
            e = swept[0]
            with self._db() as c:
                facts = self.sweeps._lora_facts(c, str(e.get("path") or ""))
                row = c.execute("select civitai_model_id, civitai_version_id from loras where path = ?",
                                (facts.get("path"),)).fetchone()
            lora = {"name": facts.get("name"), "path": facts.get("path"),
                    "weight": e.get("weight_s1", e.get("strength")),
                    "model_id": row["civitai_model_id"] if row else None,
                    "version_id": row["civitai_version_id"] if row else None}
            if not lora["version_id"]:                  # 2026-11-20: not identified in the catalog - try the file name
                lora.update(self._ids_from_name(str(facts.get("path") or e.get("path") or "")))
        ref = self.cardex._reference(cells, cell) if lora else None
        tp = (chunk.get("loader") or {}).get("transformer_path") or (cell.get("overrides") or {}).get("checkpoint") or ""
        ckpt = os.path.splitext(os.path.basename(str(tp)))[0] or str(manifest.get("checkpoint") or "")
        with self._db() as c:
            st = c.execute("select stars, notes from stacks where sweep_id = ? and cell_file = ?",
                           (sweep_id, file_name)).fetchone() if c.execute(
                "select 1 from sqlite_master where name='stacks'").fetchone() else None
            done = [dict(r) for r in c.execute("select post_id, url, created from civitai_posts where sweep_id = ? "
                                               "and cell_file = ?", (sweep_id, file_name))]
        return {"lora": lora, "pair": bool(ref), "ref_file": ref["file"] if ref else None, "checkpoint": ckpt,
                "checkpoint_version": self._version_from_path(tp), "stars": st["stars"] if st else None,
                "title": (f"{lora['name']} on {ckpt}" if lora else ckpt)[:180], "posted_before": done,
                "has_key": bool(self._key()),
                "prompt": (cell.get("overrides") or {}).get("prompt") or chunk.get("sweep_prompt")
                or (chunk.get("ultra") or {}).get("prompt") or ""}

    # -- the image with Civitai-readable metadata ----------------------------------------------------------------------
    @staticmethod
    def _parameters(chunk: Dict[str, Any], prompt: str, ckpt: str, ckpt_vid: Optional[int],
                    lora: Optional[Dict[str, Any]], size, seed=None) -> str:
        u = dict(chunk.get("ultra") or {})
        if seed is not None:
            u["seed"] = seed
        res = []
        if ckpt_vid:
            res.append({"type": "checkpoint", "modelVersionId": ckpt_vid})
        if lora and lora.get("version_id"):
            res.append({"type": "lora", "weight": float(lora.get("weight") or 1.0), "modelVersionId": int(lora["version_id"])})
        bits = [f"Steps: {u.get('s1_steps', '')}", f"Sampler: {u.get('s1_sampler', '')}",
                f"Schedule type: {u.get('s1_schedule', '')}", f"Seed: {u.get('seed', '')}",
                f"Size: {size[0]}x{size[1]}", f"Model: {ckpt}"]
        if lora:
            bits.append(f"Lora: {lora.get('name')}:{lora.get('weight')}")
        line = ", ".join(b for b in bits if not b.endswith(": ")) + ", Civitai resources: " + json.dumps(res)
        return (prompt.strip() + "\n" if prompt.strip() else "") + line

    @staticmethod
    def _label(img, text: str):
        """Burn a caption into the bottom-left corner (the reference image of a pair: 'no LoRA')."""
        from PIL import ImageDraw, ImageFont
        d = ImageDraw.Draw(img, "RGBA")
        size = max(18, img.height // 28)
        font = None
        for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        font = font or ImageFont.load_default()
        pad = size // 2
        w = int(d.textlength(text, font=font))
        x0, y1 = pad, img.height - pad
        d.rectangle([x0, y1 - size - pad, x0 + w + 2 * pad, y1], fill=(0, 0, 0, 170))
        d.text((x0 + pad, y1 - size - pad // 2), text, font=font, fill=(255, 255, 255, 255))
        return img

    def _prepared(self, path: str, params: str, label: str = ""):
        from PIL import Image, PngImagePlugin
        with Image.open(path) as im:
            im.load()
            img = im.convert("RGB")
        if label:
            img = self._label(img, label)
        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", params)
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=info, optimize=True)
        if buf.tell() <= MAX_BYTES:
            return buf.getvalue(), "image/png", img.size
        exif = img.getexif()
        exif.get_ifd(0x8769)[0x9286] = b"UNICODE\x00" + params.encode("utf-16-be")       # EXIF UserComment
        for q in (95, 90, 85):
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q, exif=exif.tobytes())
            if buf.tell() <= MAX_BYTES:
                break
        return buf.getvalue(), "image/jpeg", img.size

    def _upload(self, path: str, params: str, label: str = "") -> Dict[str, Any]:
        data, ctype, size = self._prepared(path, params, label)
        out = self.call("upload_image", {"data": base64.b64encode(data).decode("ascii"), "contentType": ctype})
        uuid = out.get("uuid") or out.get("id") or (out.get("image") or {}).get("uuid")
        if not uuid:
            raise CivitaiError(f"upload_image gave no uuid: {str(out)[:300]}")
        return {"uuid": uuid, "width": int(out.get("width") or size[0]), "height": int(out.get("height") or size[1])}

    # -- post ------------------------------------------------------------------------------------------------------------
    def post(self, sweep_id: str, file_name: str, pair: bool = True, include_prompt: bool = False, title: str = "",
             detail: str = "", publish: bool = False, review: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        inf = self.info(sweep_id, file_name)
        folder = self.sweeps.folder(sweep_id)
        prompt = inf["prompt"] if include_prompt else ""
        # 2026-11-20 (Eric): the LoRA image comes FIRST (it is the post's cover on the LoRA page); the reference second,
        # captioned "no LoRA" in the image itself
        files = [(file_name, inf["lora"])] + ([(inf["ref_file"], None)] if pair and inf["ref_file"] else [])
        images = []
        for f, lora in files:
            chunk = self.sweeps._chunk(os.path.join(folder, f))
            from PIL import Image
            with Image.open(os.path.join(folder, f)) as im:
                size = im.size
            cell_seed = next((c.get("seed") for c in (self.sweeps.manifest(sweep_id).get("cells") or [])
                              if c.get("file") == f), None)
            params = self._parameters(chunk, prompt, inf["checkpoint"], inf["checkpoint_version"], lora, size, cell_seed)
            images.append(self._upload(os.path.join(folder, f), params,
                                       "reference - no LoRA" if lora is None and inf["lora"] else ""))
        args: Dict[str, Any] = {"images": images, "publish": bool(publish)}
        if title.strip():
            args["title"] = title.strip()
        pair_posted = len(images) > 1
        if pair_posted and inf["lora"]:
            # 2026-11-20 (Eric): always say how to read the pair - added after his own text, if any
            note = (f"Compare image 1 (with {inf['lora']['name']}) and image 2 (the same prompt, seed and checkpoint "
                    f"without any LoRA) to see the LoRA's effect.")
            detail = (detail.strip() + "\n\n" + note) if detail.strip() else note
        if detail.strip():
            args["detail"] = detail.strip()
        # Linking the post to the LoRA version credits EVERY image in it to the LoRA - right for a single image, wrong
        # for the no-LoRA reference. So a pair is not linked: each image's own metadata names its resources instead
        # (the LoRA image lists the LoRA, the reference only the checkpoint).
        if inf["lora"] and inf["lora"].get("version_id") and not pair_posted:
            args["modelVersionId"] = int(inf["lora"]["version_id"])
        out = self.call("create_post", args)
        post = out.get("post") if isinstance(out.get("post"), dict) else out
        post_id = post.get("id") or post.get("postId")
        # 2026-11-20 (Eric): open on civitai.red, and a draft straight in its edit page (publish from there)
        url = (f"https://civitai.red/posts/{post_id}" + ("" if publish else "/edit")) if post_id else ""
        result = {"ok": True, "post_id": post_id, "url": url, "images": len(images), "published": bool(publish)}
        review_id = None
        if review and inf["lora"] and inf["lora"].get("model_id") and inf["lora"].get("version_id"):
            rv = {"modelId": int(inf["lora"]["model_id"]), "modelVersionId": int(inf["lora"]["version_id"]),
                  "rating": max(1, min(5, float(review.get("rating") or 5))),
                  "recommended": bool(review.get("recommended", True))}
            if str(review.get("details") or "").strip():
                rv["details"] = str(review["details"]).strip()
            try:
                mine = self.call("get_my_resource_review", {"modelId": rv["modelId"], "modelVersionId": rv["modelVersionId"]})
                existing = (mine.get("review") or mine) if isinstance(mine, dict) else {}
                if isinstance(existing, dict) and existing.get("id"):
                    rv["id"] = int(existing["id"])          # update your earlier review instead of adding a second
            except CivitaiError:
                pass
            try:
                r = self.call("upsert_resource_review", rv)
                review_id = (r.get("review") or r).get("id") if isinstance(r, dict) else None
                result["review"] = {"ok": True, "id": review_id, "updated": "id" in rv}
            except CivitaiError as error:
                result["review"] = {"ok": False, "error": str(error)}
        elif review:
            result["review"] = {"ok": False, "error": "this LoRA has no Civitai model / version id in the catalog"}
        with self._db() as c:
            c.execute("insert or replace into civitai_posts values (?, ?, ?, ?, ?, ?, ?)",
                      (sweep_id, file_name, post_id, url, review_id, int(bool(publish)),
                       datetime.now().isoformat(timespec="seconds")))
        return result
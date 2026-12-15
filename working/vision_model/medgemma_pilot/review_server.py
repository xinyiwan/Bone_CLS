"""
Local review UI for MedGemma inference results (no web framework needed).

Reads inference_results.csv (one row per image, produced by run_medgemma.py
--mode infer) and serves a small site to eyeball, per subject and feature:
the crop image, the model's prediction + reason, and the ground-truth label.

    python review_server.py --results inference_results.csv --port 8000
    # then open http://localhost:8000

Only images referenced in the CSV are served (path whitelist), and the paths
must be reachable from wherever you run this (they're absolute in the pipeline
output, e.g. /output/.../shape/T1W_axial_10.png). Stdlib only: no pip installs
beyond pandas, which the pilot already uses.
"""

from __future__ import annotations

import argparse
import html
import mimetypes
import urllib.parse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

import pandas as pd

# Populated in main(): case_id -> feature_name -> list[row-dict]; and the map
# from the image path written in the CSV to the local file we actually serve
# (identity on the cluster; rewritten when reviewing a local copy of the data).
DATA: Dict[str, Dict[str, List[dict]]] = {}
IMAGE_WHITELIST: Dict[str, Path] = {}

# The CSVs carry absolute cluster paths, which are correct when the server runs
# on the cluster -- the default. Under --copy-local (reviewing a local copy of
# the data) those prefixes are rewritten to this checkout instead; longest
# prefix wins, and --path-map REMOTE=LOCAL adds more.
COPY_LOCAL = False
REPO_ROOT = Path(__file__).resolve().parents[3]
PATH_MAP: List[tuple] = [
    ("/projects/prjs1779/BONE-AI/output", str(REPO_ROOT / "output")),
    ("/scratch-shared/xwan1/BONE-AI", str(REPO_ROOT / "BONE-AI")),
]
# The local copy of output/preprocess groups cases under a preprocessing-variant
# directory (all_feature/, shape_256/, ...) that the cluster paths don't have.
# If a mapped path is missing, retry with each of these dirs spliced in.
VARIANT_PARENTS: List[Path] = [REPO_ROOT / "output" / "preprocess"]
# Run configuration read off the result rows (model / shot count / contour), so
# the page states which run it is showing. Blank for pre-schema CSVs.
RUN_INFO: Dict[str, object] = {}

# Columns kept per row. The last few are stamped by run_medgemma.infer() and are
# absent from CSVs written before that schema change -> default to "".
ROW_COLS = (
    "plane", "modality", "image_path", "parsed_label",
    "reason", "ground_truth_label", "correct", "input_text", "thinking", "raw_output",
    "fed_image_path", "has_contour", "model_id", "num_few_shot", "use_contour",
    "observation",
)


def resolve_image(path: str) -> Path:
    """Map an image path recorded in the CSV onto a local file.

    Without --copy-local the recorded path is the real path (we're on the
    cluster) and is used as-is. Otherwise applies PATH_MAP (longest prefix
    first) and, if the result doesn't exist, tries splicing a preprocessing-
    variant directory into the path. Returns the best candidate even when
    nothing exists, so /img can report 404 with the path it looked for."""
    if not COPY_LOCAL:
        return Path(path)

    mapped = path
    for remote, local in sorted(PATH_MAP, key=lambda kv: -len(kv[0])):
        if path == remote or path.startswith(remote.rstrip("/") + "/"):
            mapped = local.rstrip("/") + path[len(remote.rstrip("/")):]
            break

    p = Path(mapped)
    if p.is_file():
        return p
    for parent in VARIANT_PARENTS:
        try:
            tail = p.relative_to(parent)
        except ValueError:
            continue
        if not parent.is_dir():
            continue
        for variant in sorted(d for d in parent.iterdir() if d.is_dir()):
            cand = variant / tail
            if cand.is_file():
                return cand
    return p


def truthy(s) -> bool:
    return str(s).strip().lower() in {"true", "1", "yes"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(results_csv: Path) -> None:
    df = pd.read_csv(results_csv, dtype=str).fillna("")

    # The aggregate output (results_sanity.csv) is one row per (case, feature)
    # with the per-image rows already majority-voted away -- it has no image
    # paths, prompts or reasons, so there is nothing for this UI to show. Name
    # the mistake instead of reporting a bare missing column.
    if "image_path" not in df.columns and "num_images_used" in df.columns:
        raise SystemExit(
            f"{results_csv} looks like the AGGREGATED results (one row per case/feature, "
            "written by --mode aggregate). It has no image paths, so it can't be reviewed here.\n"
            "Point --results at the per-image CSV instead -- the --mode infer --out file, "
            "e.g. inference_results.csv. For a sharded multi-GPU run, merge the shards "
            "while keeping one row per image:\n"
            "  python run_medgemma.py --mode combine --inference-results inference_results.shard*.csv "
            "--out inference_results_all.csv\n"
            "For the aggregated numbers use: python run_medgemma.py --mode eval --results "
            f"{results_csv}"
        )
    for col in ("case_id", "feature_name", "image_path", "parsed_label"):
        if col not in df.columns:
            raise SystemExit(f"{results_csv}: missing required column {col!r} (have {list(df.columns)})")

    for _, r in df.iterrows():
        row = {k: r.get(k, "") for k in ROW_COLS}
        DATA.setdefault(r["case_id"], {}).setdefault(r["feature_name"], []).append(row)
        # Serve (and display) the image the model actually saw. fed_image_path is
        # the contour overlay under --use-contour; fall back to the crop path for
        # rows written before that column existed.
        for col in ("image_path", "fed_image_path"):
            if row[col] and row[col] not in IMAGE_WHITELIST:
                IMAGE_WHITELIST[row[col]] = resolve_image(row[col])

    RUN_INFO.update(_run_info(df))

    missing = sum(1 for p in IMAGE_WHITELIST.values() if not p.is_file())
    if missing:
        hint = ("add a mapping with --path-map REMOTE=LOCAL" if COPY_LOCAL else
                "pass --copy-local if you are reviewing a local copy of the data")
        print(f"warning: {missing}/{len(IMAGE_WHITELIST)} image(s) not found on disk -- {hint}")


def _run_info(df: pd.DataFrame) -> Dict[str, object]:
    """Summarize the run config stamped on the rows. Values are lists because one
    CSV can hold several appended runs (resume with different flags)."""
    def distinct(col: str) -> List[str]:
        if col not in df.columns:
            return []
        return sorted({str(v).strip() for v in df[col] if str(v).strip()})

    contour_col = df["has_contour"] if "has_contour" in df.columns else None
    return {
        "models": distinct("model_id"),
        "shots": distinct("num_few_shot"),
        "use_contour": distinct("use_contour"),
        # Images where the overlay swap actually happened -- can be lower than the
        # requested flag suggests, since infer() falls back when no overlay exists.
        "n_contour": int(sum(truthy(v) for v in contour_col)) if contour_col is not None else 0,
        "n_rows": len(df),
    }


def image_of(r: dict) -> str:
    return r.get("fed_image_path") or r.get("image_path", "")


def majority(labels: List[str]) -> str:
    valid = [l for l in labels if l and l != "PARSE_FAILED"]
    if not valid:
        return "PARSE_FAILED"
    counts = Counter(valid)
    top = max(counts.values())
    for l in valid:                       # first-seen wins ties (matches run_medgemma.aggregate)
        if counts[l] == top:
            return l
    return valid[0]


def feature_gt(rows: List[dict]) -> str:
    for r in rows:
        if r["ground_truth_label"]:
            return r["ground_truth_label"]
    return "unknown"


def has_gt(gt: str) -> bool:
    return gt.strip().lower() not in {"", "unknown"}


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1a1a1a; }}
 a {{ color: #2557a7; text-decoration: none; }} a:hover {{ text-decoration: underline; }}
 h1 {{ font-size: 20px; }} h2 {{ font-size: 17px; margin-top: 28px; border-bottom: 1px solid #ddd; padding-bottom: 4px; }}
 table {{ border-collapse: collapse; }} td, th {{ padding: 6px 12px; border-bottom: 1px solid #eee; text-align: left; }}
 .grid {{ display: flex; flex-wrap: wrap; gap: 16px; }}
 .card {{ border: 1px solid #ddd; border-radius: 8px; padding: 10px; width: 240px; }}
 .card img {{ width: 220px; height: 220px; object-fit: contain; background: #000; border-radius: 4px; }}
 .meta {{ font-size: 12px; color: #666; margin: 6px 0 2px; }}
 .reason {{ font-size: 13px; color: #333; margin-top: 4px; }}
 .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 600; }}
 .ok {{ background: #e3f4e4; color: #1a7f37; }}
 .bad {{ background: #fce8e6; color: #c5221f; }}
 .neutral {{ background: #eef; color: #333; }}
 .fail {{ background: #fff3cd; color: #856404; }}
 .summary {{ background: #f6f8fa; border: 1px solid #ddd; border-radius: 8px; padding: 12px 18px; margin-bottom: 20px; }}
 .summary h1 {{ margin: 0 0 4px; }}
 .runinfo {{ margin-top: 10px; padding-top: 8px; border-top: 1px solid #e3e3e3; font-size: 13px; }}
 .runinfo code {{ background: #eceff4; padding: 1px 5px; border-radius: 3px; font-size: 12px; }}
 .path {{ color: #999; font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
 .statgrid {{ display: flex; gap: 40px; flex-wrap: wrap; margin-top: 8px; }}
 .statgrid h3 {{ font-size: 13px; margin: 0 0 4px; color: #666; text-transform: uppercase; letter-spacing: .03em; }}
 details.raw {{ margin-top: 6px; }}
 details.raw summary {{ cursor: pointer; font-size: 12px; color: #2557a7; }}
 details.raw pre {{ white-space: pre-wrap; word-break: break-word; font-size: 11px; line-height: 1.4;
                   max-height: 320px; overflow: auto; background: #f7f7f7; padding: 8px; border-radius: 4px; margin: 6px 0 0; }}
</style></head><body>{body}</body></html>"""


def esc(s) -> str:
    return html.escape(str(s))


def img_url(path: str) -> str:
    return "/img?path=" + urllib.parse.quote(path, safe="")


def pred_badge(pred: str, gt: str) -> str:
    if pred == "PARSE_FAILED":
        return f'<span class="badge fail">{esc(pred)}</span>'
    if not has_gt(gt):
        return f'<span class="badge neutral">{esc(pred)}</span>'
    cls = "ok" if pred.strip().lower() == gt.strip().lower() else "bad"
    return f'<span class="badge {cls}">{esc(pred)}</span>'


def _is_correct(r: dict) -> bool:
    return r["correct"].strip().lower() in {"true", "1"}


def acc_str(correct: int, scored: int) -> str:
    return f"{correct}/{scored} ({correct / scored * 100:.0f}%)" if scored else "—"


def compute_stats():
    """Overall + per-orientation + per-modality (correct, scored) over every
    image that has a known ground truth."""
    overall = [0, 0]
    by_plane: Dict[str, list] = {}
    by_modality: Dict[str, list] = {}
    for feats in DATA.values():
        for frows in feats.values():
            for r in frows:
                if not has_gt(r["ground_truth_label"]):
                    continue
                c = 1 if _is_correct(r) else 0
                overall[0] += c
                overall[1] += 1
                for key, table in ((r["plane"] or "?", by_plane), (r["modality"] or "?", by_modality)):
                    table.setdefault(key, [0, 0])
                    table[key][0] += c
                    table[key][1] += 1
    return overall, by_plane, by_modality


def _stat_table(title: str, table: Dict[str, list]) -> str:
    rows = "".join(
        f"<tr><td>{esc(k)}</td><td>{acc_str(c, n)}</td></tr>"
        for k, (c, n) in sorted(table.items())
    )
    return f"<div><h3>by {title}</h3><table>{rows}</table></div>"


def _shot_label(shots: List[str]) -> str:
    """'zero-shot' / '4-shot' / '0, 4-shot' when a CSV mixes appended runs."""
    if not shots:
        return "unknown"
    parts = ["zero-shot" if s in {"0", ""} else f"{s}-shot" for s in shots]
    return ", ".join(dict.fromkeys(parts))


def run_info_html() -> str:
    """The run configuration, so a page is never ambiguous about which model /
    prompt setup produced the numbers below it."""
    if not RUN_INFO.get("models") and not RUN_INFO.get("shots"):
        return ('<div class="runinfo"><b>run config:</b> '
                '<span class="meta">not recorded in this CSV (written before the '
                'model_id / num_few_shot / has_contour columns were added)</span></div>')

    n_contour, n_rows = int(RUN_INFO["n_contour"]), int(RUN_INFO["n_rows"])
    if n_contour == 0:
        contour = '<span class="badge neutral">no contour</span>'
    elif n_contour == n_rows:
        contour = '<span class="badge ok">contour overlay</span>'
    else:                                  # some rows fell back to the plain crop
        contour = (f'<span class="badge fail">contour on {n_contour}/{n_rows} images</span>'
                   ' <span class="meta">(rest fell back to the plain crop — no _overlay found)</span>')

    models = ", ".join(RUN_INFO["models"]) or "unknown"
    return (
        '<div class="runinfo">'
        f'<b>model:</b> <code>{esc(models)}</code>'
        f' &nbsp;·&nbsp; <b>prompt:</b> {esc(_shot_label(RUN_INFO["shots"]))}'
        f' &nbsp;·&nbsp; <b>image:</b> {contour}'
        "</div>"
    )


def summary_html() -> str:
    overall, by_plane, by_modality = compute_stats()
    return (
        '<div class="summary">'
        f"<h1>Overall accuracy: {acc_str(*overall)}</h1>"
        '<span class="meta">correct / scored images (only images with a known ground truth)</span>'
        + run_info_html()
        + '<div class="statgrid">'
        + _stat_table("orientation", by_plane)
        + _stat_table("modality", by_modality)
        + "</div></div>"
    )


def index_html() -> str:
    rows = []
    for case_id in sorted(DATA):
        feats = DATA[case_id]
        n_img = sum(len(v) for v in feats.values())
        n_scored = n_correct = 0
        for frows in feats.values():
            for r in frows:
                if has_gt(r["ground_truth_label"]):
                    n_scored += 1
                    if _is_correct(r):
                        n_correct += 1
        acc = acc_str(n_correct, n_scored) if n_scored else "—"
        rows.append(
            f'<tr><td><a href="/subject?id={urllib.parse.quote(case_id)}">{esc(case_id)}</a></td>'
            f"<td>{len(feats)}</td><td>{n_img}</td><td>{acc}</td></tr>"
        )
    body = (
        summary_html()
        + f"<h1>MedGemma review — {len(DATA)} subject(s)</h1>"
        "<table><tr><th>subject</th><th>features</th><th>images</th><th>correct/scored</th></tr>"
        + "".join(rows) + "</table>"
    )
    return PAGE.format(title="MedGemma review", body=body)


def subject_html(case_id: str) -> str:
    feats = DATA[case_id]
    sections = [f'<h1><a href="/">&larr; all subjects</a> &nbsp; {esc(case_id)}</h1>',
                f'<div class="summary">{run_info_html()}</div>']
    for feature in sorted(feats):
        rows = feats[feature]
        gt = feature_gt(rows)
        maj = majority([r["parsed_label"] for r in rows])
        header = (
            f"<h2>{esc(feature)} "
            f'&nbsp;<span class="meta">ground truth: <b>{esc(gt)}</b> &nbsp;|&nbsp; '
            f"majority prediction: </span>{pred_badge(maj, gt)}</h2>"
        )
        cards = []
        for r in rows:
            reason = esc(r["reason"]) if r["reason"] else '<i style="color:#999">(no reason)</i>'
            inp = r.get("input_text", "")
            input_block = (
                f"<details class='raw'><summary>input / prompt</summary>"
                f"<pre>{esc(inp)}</pre></details>" if inp else ""
            )
            # --observe-first only: the open description the feature answer followed.
            obs = r.get("observation", "")
            obs_block = (
                f"<details class='raw' open><summary>observation (open description, step 1)</summary>"
                f"<pre>{esc(obs)}</pre></details>" if obs else ""
            )
            think = r.get("thinking", "")
            think_block = (
                f"<details class='raw'><summary>model thinking (chain-of-thought)</summary>"
                f"<pre>{esc(think)}</pre></details>" if think else ""
            )
            raw = r.get("raw_output", "")
            raw_block = (
                f"<details class='raw'><summary>full raw output</summary>"
                f"<pre>{esc(raw)}</pre></details>" if raw else ""
            )
            # Show the image that was fed (contour overlay when there was one) and
            # say so, so a red outline on screen is never mistaken for the crop.
            fed = image_of(r)
            contour_tag = " · <b>contour</b>" if truthy(r.get("has_contour")) else ""
            cards.append(
                '<div class="card">'
                f'<img src="{img_url(fed)}" loading="lazy">'
                f'<div class="meta">{esc(r["modality"])} · {esc(r["plane"])}{contour_tag}</div>'
                f'<div class="meta path" title="{esc(fed)}">{esc(Path(fed).name)}</div>'
                f'<div>prediction: {pred_badge(r["parsed_label"], gt)}</div>'
                f'<div class="reason">{reason}</div>'
                f"{obs_block}"
                f"{think_block}"
                f"{input_block}"
                f"{raw_block}"
                "</div>"
            )
        sections.append(header + '<div class="grid">' + "".join(cards) + "</div>")
    return PAGE.format(title=f"{case_id} — review", body="".join(sections))


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"      # keep-alive + reliable Content-Length framing

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            self._send(index_html().encode(), "text/html; charset=utf-8")
        elif parsed.path == "/subject":
            cid = (qs.get("id") or [""])[0]
            if cid in DATA:
                self._send(subject_html(cid).encode(), "text/html; charset=utf-8")
            else:
                self._send(b"unknown subject", "text/plain", 404)
        elif parsed.path == "/img":
            path = (qs.get("path") or [""])[0]
            if path not in IMAGE_WHITELIST:        # only serve images named in the CSV
                self._send(b"forbidden", "text/plain", 403)
                return
            p = IMAGE_WHITELIST[path]
            if not p.is_file():
                self._send(f"image not found on disk: {p}".encode(), "text/plain", 404)
                return
            ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
            self._send(p.read_bytes(), ctype)
        else:
            self._send(b"not found", "text/plain", 404)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=Path("inference_results.csv"),
                    help="per-image results CSV from run_medgemma.py --mode infer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--copy-local", action="store_true",
                    help="the images were copied off the cluster: rewrite the cluster path "
                         "prefixes in the CSV onto this checkout (default: use them as-is)")
    ap.add_argument("--path-map", action="append", default=[], metavar="REMOTE=LOCAL",
                    help="extra prefix rewrite for --copy-local (repeatable); longest "
                         "matching prefix wins, ties go to the flag")
    args = ap.parse_args()

    global COPY_LOCAL
    COPY_LOCAL = args.copy_local
    for m in args.path_map:
        if "=" not in m:
            raise SystemExit(f"--path-map expects REMOTE=LOCAL, got {m!r}")
        remote, local = m.split("=", 1)
        PATH_MAP.insert(0, (remote, local))

    load(args.results)
    n_img = sum(len(v) for feats in DATA.values() for v in feats.values())
    print(f"loaded {len(DATA)} subject(s), {n_img} image row(s) from {args.results}")
    print(f"serving at http://{args.host}:{args.port}  (Ctrl-C to stop)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""Compare vtracer 0.6 stacked vs 1.0 mosaic (cutout) on white-bg scorer.

Variants
  A: existing 0.6.5 stacked on dirty (reuse vtracer_svg when present) — all items
  D: vtracer 1.0 --hierarchical cutout (mosaic) on dirty — icons only
  E: vtracer 1.0 --hierarchical stacked — icons only (control)

Procedural stays on 0.6 for the main compare (no D/E).
Scores via score/compare.py white composite (SSIM / L1 / complexity).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_cargo = Path.home() / ".cargo" / "bin"
if _cargo.is_dir():
    os.environ["PATH"] = str(_cargo) + os.pathsep + os.environ.get("PATH", "")

try:
    from refine.run import select_subset  # noqa: E402
except ImportError:
    select_subset = None  # type: ignore[assignment]
from refine.snap import rasterize_svg_text  # noqa: E402
from score.compare import (  # noqa: E402
    composite_on_bg,
    count_complexity,
    fidelity_score,
    gap_heuristic,
    multi_scale_mse_ssim,
)

def _pick_bin(*cands: Path) -> str:
    for p in cands:
        if p.exists():
            return str(p)
    return str(cands[-1])


VTRACER06 = _pick_bin(
    Path.home() / ".cargo" / "bin" / "vtracer.exe",
    Path.home() / ".cargo" / "bin" / "vtracer",
)
VTRACER1 = _pick_bin(
    ROOT / "vtracer1" / "bin" / "vtracer.exe",
    ROOT / "vtracer1" / "bin" / "vtracer",
)


def _rel(path: Path, root: Path = ROOT) -> str:
    path = path.resolve()
    root = root.resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _load_val(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _l1_rgb(pred: Image.Image, gt: Image.Image, size: int = 256) -> float:
    a = np.asarray(
        composite_on_bg(pred).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64
    )
    b = np.asarray(
        composite_on_bg(gt).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64
    )
    return float(np.mean(np.abs(a - b)) / 255.0)


def _score_svg_text(svg_text: str, gt_img: Image.Image, size: int = 256) -> dict[str, Any]:
    img = rasterize_svg_text(svg_text, size=size)
    metrics = multi_scale_mse_ssim(img, gt_img)
    metrics["gap"] = gap_heuristic(img)
    metrics["lpips"] = None
    complex_ = count_complexity(svg_text)
    return {
        "metrics": metrics,
        "complexity": complex_,
        "fidelity": fidelity_score(metrics),
        "ssim_mean": float(metrics["ssim_mean"]),
        "l1": _l1_rgb(img, gt_img, size=size),
    }


def _payload(sc: dict[str, Any]) -> dict[str, Any]:
    return {
        "ssim": sc["ssim_mean"],
        "l1": sc["l1"],
        "fidelity": sc["fidelity"],
        "complexity": sc["complexity"]["complexity"],
        "detail": sc["complexity"],
        "mse_mean": sc["metrics"]["mse_mean"],
    }


def shared_edge_stats(svg_text: str, prec: int = 0) -> dict[str, Any]:
    """Undirected endpoint-edge reuse: cutout mosaic should share most edges."""
    edges: Counter = Counter()
    for d in re.findall(r'\bd="([^"]*)"', svg_text):
        tokens = re.findall(
            r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d
        )
        x = y = sx = sy = None
        i = 0
        pts: list[tuple[float, float]] = []
        cmd = None
        while i < len(tokens):
            t = tokens[i]
            if re.match(r"[A-Za-z]", t):
                cmd = t
                i += 1
                if cmd in "Zz":
                    if pts and sx is not None:
                        pts.append((sx, sy))
                continue
            if cmd in "Mm":
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "m" and x is not None:
                    nx += x
                    ny += y
                x, y = nx, ny
                sx, sy = x, y
                pts.append((x, y))
            elif cmd in "Ll":
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "l":
                    nx += x
                    ny += y
                pts.append((nx, ny))
                x, y = nx, ny
            elif cmd in "Cc":
                vals = [float(tokens[i + j]) for j in range(6)]
                i += 6
                if cmd == "c":
                    vals[0] += x
                    vals[1] += y
                    vals[2] += x
                    vals[3] += y
                    vals[4] += x
                    vals[5] += y
                pts.append((vals[4], vals[5]))
                x, y = vals[4], vals[5]
            elif cmd in "Hh":
                nx = float(tokens[i])
                i += 1
                if cmd == "h":
                    nx += x
                pts.append((nx, y))
                x = nx
            elif cmd in "Vv":
                ny = float(tokens[i])
                i += 1
                if cmd == "v":
                    ny += y
                pts.append((x, ny))
                y = ny
            else:
                i += 1
        for a, b in zip(pts, pts[1:]):
            ra = (round(a[0], prec), round(a[1], prec))
            rb = (round(b[0], prec), round(b[1], prec))
            if ra == rb:
                continue
            edges[tuple(sorted([ra, rb]))] += 1
    n = len(edges)
    shared = sum(1 for v in edges.values() if v >= 2)
    return {
        "n_edges": n,
        "n_shared_ge2": shared,
        "shared_pct": float(100.0 * shared / n) if n else 0.0,
    }


def run_vtracer1(
    raster: Path,
    out_svg: Path,
    *,
    hierarchical: str,
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    path_precision: int = 3,
    palette: str | None = None,
    max_colors: int | None = None,
) -> dict[str, Any]:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        VTRACER1,
        "--input",
        str(raster),
        "--output",
        str(out_svg),
        "--hierarchical",
        hierarchical,
        "--mode",
        mode,
        "--filter-speckle",
        str(filter_speckle),
        "--color-precision",
        str(color_precision),
        "--path-precision",
        str(path_precision),
    ]
    if palette:
        cmd.extend(["--palette", palette])
    if max_colors is not None:
        cmd.extend(["--max-colors", str(max_colors)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_svg.exists() or out_svg.stat().st_size == 0:
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout or "vtracer1 failed").strip(),
            "cmd": cmd,
        }
    text = out_svg.read_text(encoding="utf-8", errors="replace")
    return {"ok": True, "svg_path": str(out_svg), "svg_text": text, "cmd": cmd}


def process_one(row: dict[str, Any], root: Path, work_dir: Path) -> dict[str, Any]:
    item_id = row["id"]
    pack = row.get("source_pack") or "other"
    is_icon = pack != "procedural"
    dirty_path = root / row["dirty_path"]
    gt_path = root / row["gt_png"]
    gt_img = Image.open(gt_path).convert("RGBA")

    item_dir = work_dir / item_id.replace("/", "_")
    item_dir.mkdir(parents=True, exist_ok=True)

    # --- A: 0.6 stacked ---
    vt_path = root / row["vtracer_svg"] if row.get("vtracer_svg") else None
    if vt_path and vt_path.exists():
        svg_a = vt_path.read_text(encoding="utf-8", errors="replace")
        a_src = "existing_baseline"
        a_path = _rel(vt_path, root)
    else:
        a_out = item_dir / "A_vtracer06_stacked.svg"
        cmd = [
            VTRACER06,
            "--input",
            str(dirty_path),
            "--output",
            str(a_out),
            "--colormode",
            "color",
            "--hierarchical",
            "stacked",
            "--mode",
            "spline",
            "--filter_speckle",
            "4",
            "--color_precision",
            "6",
            "--corner_threshold",
            "60",
            "--path_precision",
            "3",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not a_out.exists():
            raise RuntimeError(f"vtracer 0.6 failed: {proc.stderr or proc.stdout}")
        svg_a = a_out.read_text(encoding="utf-8", errors="replace")
        a_src = "fresh"
        a_path = _rel(a_out, root)
    sc_a = _score_svg_text(svg_a, gt_img)
    edge_a = shared_edge_stats(svg_a)

    out: dict[str, Any] = {
        "id": item_id,
        "source_pack": pack,
        "is_icon": is_icon,
        "A": {
            **_payload(sc_a),
            "src": a_src,
            "svg": a_path,
            "version": "0.6.5",
            "hierarchical": "stacked",
            "shared_edges": edge_a,
        },
        "D": None,
        "E": None,
        "deltas": {},
    }

    if is_icon:
        # --- D: 1.0 cutout mosaic ---
        d_out = item_dir / "D_vtracer1_cutout.svg"
        vt_d = run_vtracer1(dirty_path, d_out, hierarchical="cutout", mode="spline")
        if not vt_d.get("ok"):
            out["D"] = {"ok": False, "error": vt_d.get("error")}
        else:
            sc_d = _score_svg_text(vt_d["svg_text"], gt_img)
            edge_d = shared_edge_stats(vt_d["svg_text"])
            out["D"] = {
                **_payload(sc_d),
                "ok": True,
                "src": "vtracer1_cutout",
                "svg": _rel(d_out, root),
                "version": "1.0.0-alpha.4",
                "hierarchical": "cutout",
                "mode": "spline",
                "shared_edges": edge_d,
            }
            out["deltas"]["ssim_D_minus_A"] = sc_d["ssim_mean"] - sc_a["ssim_mean"]
            out["deltas"]["l1_D_minus_A"] = sc_d["l1"] - sc_a["l1"]
            out["deltas"]["cx_D_minus_A"] = (
                sc_d["complexity"]["complexity"] - sc_a["complexity"]["complexity"]
            )

        # --- E: 1.0 stacked control ---
        e_out = item_dir / "E_vtracer1_stacked.svg"
        vt_e = run_vtracer1(dirty_path, e_out, hierarchical="stacked", mode="spline")
        if not vt_e.get("ok"):
            out["E"] = {"ok": False, "error": vt_e.get("error")}
        else:
            sc_e = _score_svg_text(vt_e["svg_text"], gt_img)
            edge_e = shared_edge_stats(vt_e["svg_text"])
            out["E"] = {
                **_payload(sc_e),
                "ok": True,
                "src": "vtracer1_stacked",
                "svg": _rel(e_out, root),
                "version": "1.0.0-alpha.4",
                "hierarchical": "stacked",
                "mode": "spline",
                "shared_edges": edge_e,
            }
            out["deltas"]["ssim_E_minus_A"] = sc_e["ssim_mean"] - sc_a["ssim_mean"]
            out["deltas"]["cx_E_minus_A"] = (
                sc_e["complexity"]["complexity"] - sc_a["complexity"]["complexity"]
            )
            if out.get("D") and out["D"].get("ok"):
                out["deltas"]["ssim_D_minus_E"] = out["D"]["ssim"] - out["E"]["ssim"]
                out["deltas"]["cx_D_minus_E"] = out["D"]["complexity"] - out["E"]["complexity"]

    return out


def _agg(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "n": 0}
    return {
        "mean": float(statistics.mean(values)),
        "median": float(statistics.median(values)),
        "n": len(values),
    }


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    def bucket(pred):
        rows = [r for r in items if pred(r)]
        out: dict[str, Any] = {"n": len(rows)}
        for key, getter in [
            ("ssim_A", lambda r: r["A"]["ssim"]),
            ("l1_A", lambda r: r["A"]["l1"]),
            ("complexity_A", lambda r: r["A"]["complexity"]),
            ("shared_pct_A", lambda r: r["A"]["shared_edges"]["shared_pct"]),
        ]:
            out[key] = _agg([getter(r) for r in rows if getter(r) is not None])

        for var in ("D", "E"):
            ok = [r for r in rows if r.get(var) and r[var].get("ok")]
            out[f"n_{var}"] = len(ok)
            out[f"ssim_{var}"] = _agg([r[var]["ssim"] for r in ok])
            out[f"l1_{var}"] = _agg([r[var]["l1"] for r in ok])
            out[f"complexity_{var}"] = _agg([r[var]["complexity"] for r in ok])
            out[f"shared_pct_{var}"] = _agg(
                [r[var]["shared_edges"]["shared_pct"] for r in ok]
            )
            out[f"ssim_{var}_minus_A"] = _agg(
                [r["deltas"].get(f"ssim_{var}_minus_A") for r in ok if f"ssim_{var}_minus_A" in r.get("deltas", {})]
            )
            out[f"cx_{var}_minus_A"] = _agg(
                [r["deltas"].get(f"cx_{var}_minus_A") for r in ok if f"cx_{var}_minus_A" in r.get("deltas", {})]
            )
        return out

    return {
        "overall": bucket(lambda r: True),
        "icon": bucket(lambda r: r.get("is_icon")),
        "procedural": bucket(lambda r: not r.get("is_icon")),
        "by_pack": {
            pack: bucket(lambda r, p=pack: r.get("source_pack") == p)
            for pack in sorted({r.get("source_pack") or "?" for r in items})
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=Path, default=ROOT / "splits" / "val.jsonl")
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--all-val", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "refine" / "vtracer1_whitebg_out",
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=ROOT / "refine" / "vtracer1_whitebg.json",
    )
    args = ap.parse_args(argv)

    assert Path(VTRACER06).exists(), f"missing 0.6 binary: {VTRACER06}"
    assert Path(VTRACER1).exists(), f"missing 1.0 binary: {VTRACER1}"
    # sanity: versions distinct
    v06 = subprocess.run([VTRACER06, "--version"], capture_output=True, text=True)
    v1 = subprocess.run([VTRACER1, "--version"], capture_output=True, text=True)
    print("vtracer06:", (v06.stdout or v06.stderr).strip())
    print("vtracer1:", (v1.stdout or v1.stderr).strip())

    rows = _load_val(args.val)
    if args.all_val:
        subset = rows
    else:
        limit = args.val_limit or 16
        subset = select_subset(rows, limit, seed=args.seed)

    args.work_dir = args.work_dir if args.work_dir.is_absolute() else (ROOT / args.work_dir)
    args.report = args.report if args.report.is_absolute() else (ROOT / args.report)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for i, row in enumerate(subset):
        print(f"[{i+1}/{len(subset)}] {row['id']} pack={row.get('source_pack')}", flush=True)
        try:
            item = process_one(row, ROOT, args.work_dir)
            items.append(item)
            a = item["A"]
            msg = f"  A ssim={a['ssim']:.4f} cx={a['complexity']}"
            if item.get("D") and item["D"].get("ok"):
                d = item["D"]
                msg += (
                    f" | D(mosaic) ssim={d['ssim']:.4f} cx={d['complexity']} "
                    f"shared={d['shared_edges']['shared_pct']:.1f}%"
                )
            if item.get("E") and item["E"].get("ok"):
                e = item["E"]
                msg += f" | E(stack1) ssim={e['ssim']:.4f} cx={e['complexity']}"
            if not item.get("is_icon"):
                msg += " | procedural: 0.6 only"
            print(msg, flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL: {e}", flush=True)
            items.append(
                {
                    "id": row["id"],
                    "source_pack": row.get("source_pack"),
                    "is_icon": row.get("source_pack") != "procedural",
                    "error": str(e),
                    "A": None,
                    "D": None,
                    "E": None,
                    "deltas": {},
                }
            )

    ok_items = [r for r in items if r.get("A") is not None]
    summary = summarize(ok_items)
    report = {
        "n": len(items),
        "n_ok": len(ok_items),
        "vtracer06": VTRACER06,
        "vtracer1": VTRACER1,
        "vtracer06_version": (v06.stdout or v06.stderr).strip(),
        "vtracer1_version": (v1.stdout or v1.stderr).strip(),
        "scorer": "score/compare.py white composite",
        "policy": {
            "A": "0.6.5 stacked on dirty (reuse baseline)",
            "D": "1.0 cutout mosaic on icons only",
            "E": "1.0 stacked control on icons only",
            "procedural": "0.6 only — not replaced by 1.0",
        },
        "params": {
            "val_limit": None if args.all_val else (args.val_limit or 16),
            "all_val": bool(args.all_val),
            "seed": args.seed,
            "mode": "spline",
        },
        "summary": summary,
        "items": items,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("Wrote", args.report)

    icon = summary["icon"]
    proc = summary["procedural"]
    print("\n=== HEADLINE (white-bg) ===")
    print(
        f"icon n={icon['n']}  SSIM A(0.6)={icon['ssim_A']['mean']}  "
        f"D(1.0 mosaic)={icon['ssim_D']['mean']}  "
        f"E(1.0 stack)={icon['ssim_E']['mean']}"
    )
    print(
        f"icon complexity A={icon['complexity_A']['mean']}  "
        f"D={icon['complexity_D']['mean']}  E={icon['complexity_E']['mean']}"
    )
    print(
        f"icon shared_edge% A={icon['shared_pct_A']['mean']}  "
        f"D={icon['shared_pct_D']['mean']}  E={icon['shared_pct_E']['mean']}"
    )
    print(
        f"procedural n={proc['n']}  SSIM A(0.6)={proc['ssim_A']['mean']}  "
        f"cx A={proc['complexity_A']['mean']}  (no 1.0 — policy)"
    )


if __name__ == "__main__":
    main()

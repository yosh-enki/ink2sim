"""Tests for Task 12: controlled 5-level ablation suite and markdown report generator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from training.synthetic.generator import SyntheticRlcGenerator

from ink2sim.pipeline.orchestrator import PipelineOrchestrator

_EXPECTED_LEVEL_KEYS = (
    "level1_perception",
    "level2_erc",
    "level3_topology",
    "level4_executability",
    "level5_functional",
)


def _fake_eval_result(
    *,
    manifest_path: str,
    mean_port_oks: float | None,
    caveats: list[str] | None = None,
    n_total_samples: int = 2,
    use_oracle: bool = False,
) -> dict[str, Any]:
    return {
        "manifest_path": manifest_path,
        "n_total_samples": n_total_samples,
        "use_oracle_perception": use_oracle,
        "levels_requested": [1, 2, 3, 4, 5],
        "caveats": list(caveats or []),
        "level1_perception": {
            "n_evaluated": n_total_samples,
            "map50": 0.91,
            "map50_95": 0.72,
            "mean_port_oks": mean_port_oks,
            "mean_port_l2_px": 4.2,
            "mean_wire_iou": 0.85,
            "cer": 0.04,
            "wer": 0.12,
        },
        "level2_erc": {
            "n_evaluated": n_total_samples,
            "pass_rate": 0.95,
            "zero_dangling_rate": 1.0,
            "dc_path_valid_rate": 1.0,
            "ground_valid_rate": 1.0,
            "unsupported_refusal_precision": 0.88,
        },
        "level3_topology": {
            "n_evaluated": n_total_samples,
            "bipartite_isomorphism_rate": 0.8,
            "mean_terminal_pair_f1": 0.86,
            "mean_edit_count": 0.5,
            "mean_ned": 0.1,
        },
        "level4_executability": {
            "n_evaluated": n_total_samples,
            "overall_rate": 0.95,
            "op_rate": 1.0,
            "ac_rate": 0.9,
        },
        "level5_functional": {
            "n_evaluated": n_total_samples,
            "tol_1pct_rate": 0.75,
            "tol_5pct_rate": 0.85,
        },
    }


def test_default_ablation_matrix_matches_spec() -> None:
    from training.eval.ablation import (
        DEFAULT_ABLATION_MATRIX,
        ORACLE_IP_ABLATION_MATRIX,
        AblationRunSpec,
    )

    assert DEFAULT_ABLATION_MATRIX == (
        AblationRunSpec("dl_hybrid_full", "unet", "180deg", "hungarian3"),
        AblationRunSpec("ip_wire_baseline", "ip", "180deg", "hungarian3"),
        AblationRunSpec("crossing_off", "unet", "off", "hungarian3"),
        AblationRunSpec("crossing_twopass", "unet", "twopass", "hungarian3"),
        AblationRunSpec("assoc_nearest", "unet", "180deg", "nearest"),
    )
    assert ORACLE_IP_ABLATION_MATRIX == (
        AblationRunSpec("ip_180_hungarian3", "ip", "180deg", "hungarian3"),
        AblationRunSpec("ip_off_hungarian3", "ip", "off", "hungarian3"),
        AblationRunSpec("ip_twopass_hungarian3", "ip", "twopass", "hungarian3"),
        AblationRunSpec("ip_180_nearest", "ip", "180deg", "nearest"),
    )


def test_ablation_suite_generates_non_nested_5_level_json_and_markdown_tables(
    tmp_path: Path,
) -> None:
    from training.eval.ablation import AblationRunSpec, run_ablation_suite

    gen = SyntheticRlcGenerator(seed=7)
    manifest_path = gen.generate_dataset(
        out_dir=tmp_path / "syn",
        n_samples=3,
        degraded=False,
        split_templates=[
            "dc_divider",
            "dc_bridge_with_crossover",
            "ac_rc_lowpass",
        ],
    )
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["caveats"] = ["Synthetic oracle caveat: verify on real camera splits."]
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    out_dir = tmp_path / "reports"
    json_path, md_path = run_ablation_suite(
        {"synthetic_test": manifest_path},
        use_oracle_perception=True,
        out_dir=out_dir,
        matrix=(
            AblationRunSpec("ip_180_h3", "ip", "180deg", "hungarian3"),
            AblationRunSpec("ip_off_h3", "ip", "off", "hungarian3"),
        ),
        hog_svm_benchmark={"accuracy": 0.9125, "macro_f1": 0.9012},
    )

    assert json_path == out_dir / "ablation_report.json"
    assert md_path == out_dir / "ablation_report.md"
    assert json_path.exists()
    assert md_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["use_oracle_perception"] is True
    assert report["models_dir"] is None
    assert "synthetic_test" in report["datasets"]
    assert report["caveats_by_dataset"]["synthetic_test"] == [
        "Synthetic oracle caveat: verify on real camera splits."
    ]
    assert report["hog_svm_benchmark"] == {"accuracy": 0.9125, "macro_f1": 0.9012}
    assert report["port_head_contingency"]["threshold"] == pytest.approx(0.75)
    assert report["port_head_contingency"]["triggered"] is False

    runs = report["datasets"]["synthetic_test"]["runs"]
    assert set(runs.keys()) == {"ip_180_h3", "ip_off_h3"}
    for run_name, run_entry in runs.items():
        assert run_entry["config"]["name"] == run_name
        for level_key in _EXPECTED_LEVEL_KEYS:
            assert level_key in run_entry
            assert isinstance(run_entry[level_key], dict)
        assert "overall_score" not in run_entry
        assert "combined_score" not in run_entry

    # In oracle mode, synthetic bridge crossover should work strictly better or cleanly pass
    # at least on non-crossing samples; assert non-None real solver metrics exist.
    assert runs["ip_180_h3"]["level1_perception"]["n_evaluated"] == 3
    assert runs["ip_180_h3"]["level2_erc"]["n_evaluated"] == 3
    assert runs["ip_180_h3"]["level3_topology"]["n_evaluated"] == 3
    assert runs["ip_180_h3"]["level4_executability"]["n_evaluated"] == 3
    assert runs["ip_180_h3"]["level5_functional"]["n_evaluated"] == 3

    md = md_path.read_text(encoding="utf-8")
    assert "synthetic_test" in md
    assert "ip_180_h3" in md
    assert "ip_off_h3" in md
    # Distinct Level 1-5 sections and non-collapsed columns
    for heading in (
        "Level 1",
        "Level 2",
        "Level 3",
        "Level 4",
        "Level 5",
    ):
        assert heading in md
    for col in ("L1 mAP@0.5", "L2 ERC Pass", "L3 Iso", "L4 Overall", "L5 @1%", "L5 @5%"):
        assert col in md
    assert "Overall Score" not in md
    assert "HOG + Linear SVM" in md
    assert "0.912" in md
    assert "Dataset Caveats & Scope Notes" in md
    assert "Synthetic oracle caveat: verify on real camera splits." in md


def test_ablation_report_flags_port_head_contingency_when_oks_below_threshold() -> None:
    from training.eval.ablation import render_ablation_markdown

    report_low_real = {
        "schema_version": "1.0",
        "use_oracle_perception": False,
        "models_dir": "models/",
        "manifest_version": "m2-v1",
        "port_oks_contingency_threshold": 0.75,
        "datasets": {
            "cghd_test": {
                "manifest_path": "data/cghd_test/manifest.json",
                "n_total_samples": 100,
                "caveats": ["CGHD bbox-only training keys masked v=0."],
                "runs": {
                    "dl_hybrid_full": {
                        "config": {
                            "name": "dl_hybrid_full",
                            "wire_mode": "unet",
                            "crossing_mode": "180deg",
                            "assoc_mode": "hungarian3",
                        },
                        **_fake_eval_result(
                            manifest_path="data/cghd_test/manifest.json",
                            mean_port_oks=0.62,
                            caveats=["CGHD bbox-only training keys masked v=0."],
                            n_total_samples=100,
                        ),
                    }
                },
            }
        },
        "caveats_by_dataset": {"cghd_test": ["CGHD bbox-only training keys masked v=0."]},
    }
    md_low = render_ablation_markdown(report_low_real)
    assert "CropPortHeadRefiner" in md_low
    assert "manifest.yaml" in md_low
    assert "cghd_test" in md_low
    assert "0.620" in md_low
    assert "0.750" in md_low
    assert "CGHD bbox-only training keys masked v=0." in md_low

    # Passing real-camera OKS should NOT trigger the contingency recommendation.
    report_ok_real = json.loads(json.dumps(report_low_real))
    report_ok_real["datasets"]["cghd_test"]["runs"]["dl_hybrid_full"]["level1_perception"][
        "mean_port_oks"
    ] = 0.84
    md_ok = render_ablation_markdown(report_ok_real)
    assert "TRIGGERED" not in md_ok
    assert "0.840" in md_ok

    # Low OKS on a purely synthetic split should NOT trigger the real-camera contingency.
    report_low_syn = {
        "schema_version": "1.0",
        "use_oracle_perception": False,
        "models_dir": "models/",
        "port_oks_contingency_threshold": 0.75,
        "datasets": {
            "synthetic_degraded": {
                "manifest_path": "data/syn/manifest.json",
                "n_total_samples": 10,
                "caveats": [],
                "runs": {
                    "dl_hybrid_full": {
                        "config": {
                            "name": "dl_hybrid_full",
                            "wire_mode": "unet",
                            "crossing_mode": "180deg",
                            "assoc_mode": "hungarian3",
                        },
                        **_fake_eval_result(
                            manifest_path="data/syn/manifest.json",
                            mean_port_oks=0.60,
                            n_total_samples=10,
                        ),
                    }
                },
            }
        },
        "caveats_by_dataset": {"synthetic_degraded": []},
    }
    md_syn = render_ablation_markdown(report_low_syn)
    assert "TRIGGERED" not in md_syn


def test_ablation_suite_validation_guards_and_orchestrator_reuse(tmp_path: Path) -> None:
    from training.eval.ablation import AblationRunSpec, run_ablation_suite

    dummy_manifest = tmp_path / "m.json"
    dummy_manifest.write_text('{"samples": []}', encoding="utf-8")

    # Neither models_dir nor oracle.
    with pytest.raises(ValueError, match="models_dir.*use_oracle_perception"):
        run_ablation_suite({"syn": dummy_manifest}, out_dir=tmp_path / "o1")

    # Oracle mode rejects wire_mode='unet'.
    with pytest.raises(ValueError, match="unet"):
        run_ablation_suite(
            {"syn": dummy_manifest},
            use_oracle_perception=True,
            out_dir=tmp_path / "o2",
            matrix=(AblationRunSpec("bad_unet", "unet", "180deg", "hungarian3"),),
        )

    # Empty manifests, empty matrix, duplicate names, invalid threshold.
    with pytest.raises(ValueError, match="manifests"):
        run_ablation_suite({}, use_oracle_perception=True, out_dir=tmp_path / "o3")

    with pytest.raises(ValueError, match="matrix"):
        run_ablation_suite(
            {"syn": dummy_manifest},
            use_oracle_perception=True,
            out_dir=tmp_path / "o4",
            matrix=(),
        )

    with pytest.raises(ValueError, match="Duplicate"):
        run_ablation_suite(
            {"syn": dummy_manifest},
            use_oracle_perception=True,
            out_dir=tmp_path / "o5",
            matrix=(
                AblationRunSpec("dup", "ip", "180deg", "hungarian3"),
                AblationRunSpec("dup", "ip", "off", "hungarian3"),
            ),
        )

    with pytest.raises(ValueError, match="threshold"):
        run_ablation_suite(
            {"syn": dummy_manifest},
            use_oracle_perception=True,
            out_dir=tmp_path / "o6",
            matrix=(AblationRunSpec("ok", "ip", "180deg", "hungarian3"),),
            port_oks_contingency_threshold=1.5,
        )

    # Live models_dir loads base orchestrator once and derives clones via with_overrides.
    base_orch = MagicMock(name="base_orch")
    base_orch.manifest_version = "bundle-v2"
    cloned_orchs: list[MagicMock] = []

    def _with_overrides(**kwargs: Any) -> MagicMock:
        clone = MagicMock(name=f"clone_{kwargs}")
        clone.override_kwargs = kwargs
        cloned_orchs.append(clone)
        return clone

    base_orch.with_overrides.side_effect = _with_overrides
    matrix = (
        AblationRunSpec("dl_hybrid_full", "unet", "180deg", "hungarian3"),
        AblationRunSpec("ip_wire_baseline", "ip", "180deg", "hungarian3"),
        AblationRunSpec("crossing_off", "unet", "off", "hungarian3"),
    )

    seen_orchs: list[Any] = []

    class _StubRunner:
        def __init__(self, orchestrator: Any = None, **kwargs: Any) -> None:
            seen_orchs.append((orchestrator, kwargs))

        def evaluate_manifest(self, manifest_path: Path) -> dict[str, Any]:
            return _fake_eval_result(
                manifest_path=str(manifest_path),
                mean_port_oks=0.61,
                caveats=["Circuit1K DC-only caveat."],
            )

    with (
        patch.object(PipelineOrchestrator, "from_models_dir", return_value=base_orch) as mock_load,
        patch("training.eval.ablation.FiveLevelEvalRunner", _StubRunner),
    ):
        json_path, md_path = run_ablation_suite(
            {"circuit1k_test": dummy_manifest},
            models_dir=tmp_path / "models",
            out_dir=tmp_path / "o7",
            matrix=matrix,
        )

    assert mock_load.call_count == 1
    assert base_orch.with_overrides.call_count == 3
    assert [o for o, _ in seen_orchs] == cloned_orchs
    assert all(kw.get("use_oracle_perception") is False for _, kw in seen_orchs)

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["manifest_version"] == "bundle-v2"
    assert report["port_head_contingency"]["triggered"] is True
    assert len(report["port_head_contingency"]["triggered_splits"]) == 3
    assert report["caveats_by_dataset"]["circuit1k_test"] == ["Circuit1K DC-only caveat."]
    assert "CropPortHeadRefiner" in md_path.read_text(encoding="utf-8")


def test_ablation_cli_parses_args_and_stays_torch_free(tmp_path: Path) -> None:
    from training.eval.ablation import (
        DEFAULT_ABLATION_MATRIX,
        ORACLE_IP_ABLATION_MATRIX,
    )
    from training.eval.ablation import (
        main as ablation_main,
    )

    m1 = tmp_path / "m1.json"
    m2 = tmp_path / "m2.json"
    m1.write_text('{"samples": []}', encoding="utf-8")
    m2.write_text('{"samples": []}', encoding="utf-8")
    out_dir = tmp_path / "out"

    with patch(
        "training.eval.ablation.run_ablation_suite",
        return_value=(out_dir / "ablation_report.json", out_dir / "ablation_report.md"),
    ) as mock_run:
        rc = ablation_main(
            [
                "--models-dir",
                str(tmp_path / "models"),
                "--manifest",
                f"synthetic_degraded={m1}",
                "--manifest",
                f"cghd_test={m2}",
                "--out-dir",
                str(out_dir),
                "--port-oks-threshold",
                "0.8",
            ]
        )

    assert rc == 0
    assert mock_run.call_count == 1
    kwargs = mock_run.call_args.kwargs
    assert kwargs["models_dir"] == tmp_path / "models"
    assert kwargs["use_oracle_perception"] is False
    assert kwargs["out_dir"] == out_dir
    assert kwargs["matrix"] == DEFAULT_ABLATION_MATRIX
    assert kwargs["port_oks_contingency_threshold"] == pytest.approx(0.8)
    assert mock_run.call_args.args[0] == {"synthetic_degraded": m1, "cghd_test": m2}

    # Explicit --oracle --matrix default still aborts cleanly because default contains UNet runs.
    with pytest.raises(SystemExit) as exc_info:
        ablation_main(
            [
                "--oracle",
                "--matrix",
                "default",
                "--manifest",
                f"syn={m1}",
                "--out-dir",
                str(out_dir),
            ]
        )
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit):
        ablation_main(["--manifest", "bad_without_equals", "--out-dir", str(out_dir)])

    # End-to-end --oracle defaults to ORACLE_IP_ABLATION_MATRIX and writes both report files.
    syn_manifest = SyntheticRlcGenerator(seed=11).generate_dataset(
        out_dir=tmp_path / "syn_cli",
        n_samples=1,
        degraded=False,
        split_templates=["dc_divider"],
    )
    oracle_out = tmp_path / "oracle_out"
    rc_oracle = ablation_main(
        [
            "--oracle",
            "--manifest",
            f"synthetic_cli={syn_manifest}",
            "--out-dir",
            str(oracle_out),
        ]
    )
    assert rc_oracle == 0
    json_path = oracle_out / "ablation_report.json"
    md_path = oracle_out / "ablation_report.md"
    assert json_path.exists()
    assert md_path.exists()
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert list(report["datasets"]["synthetic_cli"]["runs"].keys()) == [
        spec.name for spec in ORACLE_IP_ABLATION_MATRIX
    ]

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, training.eval.ablation; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_ablation_report_flags_contingency_on_non_finite_port_oks(tmp_path: Path) -> None:
    from training.eval.ablation import (
        AblationRunSpec,
        _evaluate_port_head_contingency,
        render_ablation_markdown,
        run_ablation_suite,
    )

    for bad_oks in (float("nan"), float("inf")):
        report = {
            "schema_version": "1.0",
            "use_oracle_perception": False,
            "models_dir": "models/",
            "port_oks_contingency_threshold": 0.75,
            "datasets": {
                "cghd_test": {
                    "manifest_path": "data/cghd_test/manifest.json",
                    "n_total_samples": 10,
                    "caveats": [],
                    "runs": {
                        "dl_hybrid_full": {
                            "config": {
                                "name": "dl_hybrid_full",
                                "wire_mode": "unet",
                                "crossing_mode": "180deg",
                                "assoc_mode": "hungarian3",
                            },
                            **_fake_eval_result(
                                manifest_path="data/cghd_test/manifest.json",
                                mean_port_oks=bad_oks,
                                n_total_samples=10,
                            ),
                        }
                    },
                }
            },
            "caveats_by_dataset": {"cghd_test": []},
        }
        contingency = _evaluate_port_head_contingency(report["datasets"], threshold=0.75)
        assert contingency["triggered"] is True
        assert contingency["real_camera_splits_evaluated"] == 1
        assert "non-finite" in contingency["recommendation"]

        md = render_ablation_markdown(report)
        assert "> **OK:** All evaluated real-camera splits" not in md
        assert "WARNING — CONTINGENCY TRIGGERED" in md
        assert "non-finite" in md

    # Oracle mode must record models_dir=None even when caller passes a path.
    dummy_manifest = tmp_path / "syn.json"
    dummy_manifest.write_text('{"samples": []}', encoding="utf-8")
    json_path, _md_path = run_ablation_suite(
        {"syn": dummy_manifest},
        models_dir=tmp_path / "ignored_models",
        use_oracle_perception=True,
        out_dir=tmp_path / "oracle_report",
        matrix=(AblationRunSpec("ip_only", "ip", "180deg", "hungarian3"),),
    )
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["use_oracle_perception"] is True
    assert saved["models_dir"] is None


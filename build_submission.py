"""Package source, verified experiment records, PDF, and exactly one model."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ALPHA = ROOT / "AI2026_Fall_HW1_3" / "alphazero"
if not ALPHA.is_dir():
    ALPHA = ROOT / "alphazero"


def main():
    summary = json.loads((ROOT / "report_assets" / "experiment_summary.json").read_text())
    if not summary["random_threshold_met"] or not summary["mynet_beats_mlp"]:
        raise RuntimeError("Experiment has not met both performance requirements; inspect report.md")
    required = [ROOT / "report.pdf", ROOT / "2023010372_hw3_calculation.json",
                ALPHA / "checkpoint" / "mynet" / "best.pth.tar"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = ROOT / "2023010372_尹泽华_hw3.zip"
    generated_cpp = {"goboard.cpp", "gobangboard.cpp", "tictactoeboard.cpp"}
    model = required[-1]
    model_relative = "alphazero/checkpoint/mynet/best.pth.tar"
    manifest = dict(experiment=summary, model=dict(path=model_relative, bytes=model.stat().st_size,
        sha256=hashlib.sha256(model.read_bytes()).hexdigest()))
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in ALPHA.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(ALPHA)
            if any(part in {"build", "__pycache__", ".git", ".venv", "venv", "dist"} for part in relative.parts):
                continue
            if path.suffix in {".so", ".pyd", ".pyc", ".o"} or path.name in generated_cpp or path.name.endswith("_console.log"):
                continue
            if ".pth" in path.name or path.suffix == ".pt":
                if path != model:
                    continue
            archive.write(path, "alphazero/" + relative.as_posix())
        for name in ["report.pdf", "report.md", "2023010372_hw3_calculation.json", "2-3题.png",
                     "complete_hw4_report.py", "export_report.py", "build_submission.py", "requirements-report.txt"]:
            path = ROOT / name
            if path.is_file():
                archive.write(path, name)
        for path in (ROOT / "report_assets").glob("*"):
            if path.is_file():
                archive.write(path, "report_assets/" + path.name)
        archive.writestr("submission_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(output) as archive:
        models = [n for n in archive.namelist() if ".pth" in n or n.endswith(".pt")]
        assert models == [model_relative], models
        assert archive.testzip() is None
    print(f"{output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

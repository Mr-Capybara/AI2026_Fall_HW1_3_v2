"""Detached supervisor for the already running HW4 experiment and report export."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
ALPHA = ROOT / "AI2026_Fall_HW1_3" / "alphazero"
BACKUP = ROOT / "experiment_backups"
NAMES = ["mlp_7x7_3layers_exfeat_1", "mynet"]


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def update_status(stage, message):
    progress = {}
    for name in NAMES:
        folder = ALPHA / "checkpoint" / name
        rows = read_json(folder / "training_metrics.json", [])
        metadata = read_json(folder / "experiment.json", {})
        progress[name] = dict(iteration=rows[-1]["iteration"] if rows else 0,
            iterations=metadata.get("arguments", {}).get("iterations", 30),
            finished="finished_at" in metadata,
            max_winrate=max((r["wins"]/(r["wins"]+r["losses"]+r["draws"]) for r in rows[1:]), default=0))
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    status = dict(stage=stage, message=message, updated_at=stamp, supervisor_pid=os.getpid(), progress=progress)
    temporary = ROOT / "experiment_status.tmp"
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    temporary.replace(ROOT / "experiment_status.json")
    labels = dict(running="后台运行", finalizing="整理报告", completed="已完成", needs_followup="需要继续调整", failed="运行出错")
    lines = ["# 第四题实验状态", "", f"更新时间：{stamp}", "", f"状态：{labels.get(stage, stage)}", "", message, "",
             "| 模型 | 已完成轮次 | 训练期间最高 Random 胜率 | 训练及 Elo 已完成 |",
             "| --- | --- | --- | --- |"]
    for name, p in progress.items():
        lines.append(f"| {'MLP' if name.startswith('mlp') else 'MyNet'} | {p['iteration']}/{p['iterations']} | {p['max_winrate']:.0%} | {'是' if p['finished'] else '否'} |")
    lines += ["", "后台日志：`experiment_backups/background.log`。", "",
              "完成后生成 `report.md`、`report.pdf`、四张实验曲线和逐局结果。",
              "两项胜率要求均满足后，生成 `2023010372_尹泽华_hw3.zip`。", ""]
    (ROOT / "实验状态.md").write_text("\n".join(lines))
    return progress


def process_alive(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
        return stat[0] != "Z"
    except OSError:
        return False


def execute(command, cwd=ROOT):
    print("RUN", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, check=True)


def supervise(pids):
    try:
        while True:
            progress = update_status("running", "训练、Elo 评测和模型对弈在后台运行。")
            complete = all(p["finished"] for p in progress.values())
            duel = ALPHA / "checkpoint" / "head_to_head.json"
            if complete and duel.is_file():
                break
            alive = any(process_alive(pid) for pid in pids)
            if not alive:
                if complete:
                    # The detached supervisor can finish evaluation if the original launcher ended.
                    execute([sys.executable, "-B", "pit_puct_mcts.py", "--games", "50", "--search", "96", "--workers", "10"], ALPHA)
                    break
                raise RuntimeError("训练进程提前退出；已保留 checkpoint 和日志，需要检查后继续。")
            time.sleep(30)
        update_status("finalizing", "训练与对弈已完成，正在核验代码、生成报告和提交文件。")
        execute([sys.executable, "-B", "-m", "unittest", "discover", "-s", "test_examples", "-p", "test_hw4_pipeline.py", "-v"], ALPHA)
        execute([sys.executable, "-B", "-m", "unittest", "discover", "-s", "AI2026_Fall_HW1_3/code/calculation", "-p", "test_calculation.py", "-v"])
        execute([sys.executable, "-B", "complete_hw4_report.py"])
        execute([sys.executable, "-B", "export_report.py"])
        summary = read_json(ROOT / "report_assets" / "experiment_summary.json", {})
        if summary.get("random_threshold_met") and summary.get("mynet_beats_mlp"):
            execute([sys.executable, "-B", "build_submission.py"])
            update_status("completed", "第四题两项胜率要求均满足。报告、曲线、模型及提交压缩包已生成；请审阅报告和 AI 辅助使用说明。")
        else:
            update_status("needs_followup", "报告已按真实结果生成，但至少一项胜率要求未达到，需要后续检查和调参。")
    except BaseException as exc:
        traceback.print_exc()
        update_status("failed", f"后台流程出错：{exc}。实验记录和已有模型保留，详见后台日志。")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    BACKUP.mkdir(exist_ok=True)
    pidfile = BACKUP / "background.pid"
    if args.worker:
        pidfile.write_text(str(os.getpid()))
        supervise(args.pids)
        return
    if pidfile.is_file() and process_alive(int(pidfile.read_text())):
        print(f"Supervisor already running: {pidfile.read_text()}")
        return
    # Include the original launcher so head-to-head evaluation is not started twice.
    for pid in list(args.pids):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
            parent = int(fields[1])
            command = Path(f"/proc/{parent}/cmdline").read_bytes()
            if b"run_hw4_experiments.py" in command and parent not in args.pids:
                args.pids.append(parent)
        except OSError:
            pass
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR="/tmp/hw4-matplotlib", CUDA_VISIBLE_DEVICES="5")
    with (BACKUP / "background.log").open("a") as logfile:
        child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", "--pids", *map(str, args.pids)],
            cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True)
    pidfile.write_text(str(child.pid))
    print(f"Detached supervisor PID: {child.pid}")


if __name__ == "__main__":
    main()

"""通过 SSH 预约 9980 服务器的 GPU0，默认仅预检。"""

import argparse
import json
import shlex
import subprocess


def hpc(*args):
    result = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "StrictHostKeyChecking=yes", "-p", "9980",
            "yuguanchao@zz.irmv.top", shlex.join(["hpc", *args]),
        ],
        check=True, stdout=subprocess.PIPE, text=True, timeout=30,
    )
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="实际提交预约")
    parser.add_argument("--reason", default="GR00T simulation", help="预约用途")
    args = parser.parse_args()
    reason = args.reason.strip()
    if not reason:
        parser.error("用途不能为空")
    if not reason.endswith("-codex"):
        reason += "-codex"

    # HPC 向上取整，+1h 会跳过最近的整点。
    window = hpc("avail", "--start", "+1s", "--duration", "1h")
    start, end = window["start_time"], window["end_time"]
    gpu = next((g for g in window["gpus"] if g["index"] == 0), None)
    if gpu is None:
        raise SystemExit("服务器未返回 GPU0 信息")
    print(f"{start} 至 {end}，GPU0 可预约 {gpu['available_gb']} GB", flush=True)
    for record in hpc("list", "--gpu", "0") or []:
        if (record["start_time"] == start and record["end_time"] == end
                and record["memory_gb"] == 2 and record["reason"] == reason):
            print(f"已有相同预约 #{record['id']}，跳过提交")
            return
    if gpu["available_gb"] < 2:
        raise SystemExit("GPU0 可预约显存不足 2 GB")

    request = [
        "reserve", "--gpu", "0", "--mem", "2", "--start", start,
        "--end", end, "--reason", reason,
    ]
    if not args.submit:
        print("仅预检，未提交", hpc(*request, "--dry-run"))
        return

    try:
        booking, = hpc(*request)
        print(f"服务器返回预约 #{booking['id']}", flush=True)
        if not any(r["id"] == booking["id"] for r in hpc("list", "--gpu", "0") or []):
            raise SystemExit("预约列表尚未显示该记录，请先用 hpc list 核实")
        print("已核实预约", booking)
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"未能确认预约，请先用 hpc list 核实再重试。{exc}") from exc


if __name__ == "__main__":
    try:
        main()
    except (subprocess.SubprocessError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"预约预检失败。{exc}") from exc

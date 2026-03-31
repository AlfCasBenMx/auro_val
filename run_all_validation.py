import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "1_graph_convolutional_networks.py",
    "2_graph_attention_network.py",
    "3_graphsage.py",
    "4_graph_isomorphism_network.py",
]

CHECK_ORDER = [
    "Imports",
    "GPU",
    "Dataset",
    "Model",
    "Training",
    "Evaluation",
    "Visualization",
]


def parse_output(output_text):
    checks = {}
    result = (0, 7)
    for line in output_text.splitlines():
        if line.startswith("CHECKPOINT|"):
            parts = line.split("|", 3)
            if len(parts) == 4:
                _, name, state, detail = parts
                checks[name] = {"ok": state == "PASS", "detail": detail}
        elif line.startswith("RESULT|"):
            parts = line.split("|")
            if len(parts) == 3:
                try:
                    result = (int(parts[1]), int(parts[2]))
                except ValueError:
                    pass
    return checks, result


def run_script(script_path):
    cmd = [sys.executable, str(script_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    checks, result = parse_output(output)
    return proc.returncode, checks, result, output


def print_script_report(script_name, checks, result):
    passed, total = result
    print(f"\n=== {script_name} ===")
    for check_name in CHECK_ORDER:
        info = checks.get(check_name, {"ok": False, "detail": "Not executed"})
        status = "PASS" if info["ok"] else "FAIL"
        print(f"- {check_name:13} : {status:4} | {info['detail']}")
    print(f"- Result          : {passed}/{total}")


def main():
    root = Path(__file__).resolve().parent
    total_ok = 0
    total_checks = 0

    print("Running validation across all scripts...\n")

    for script_name in SCRIPTS:
        script_path = root / script_name
        if not script_path.exists():
            print(f"=== {script_name} ===")
            print("- Missing script file")
            total_checks += len(CHECK_ORDER)
            continue

        returncode, checks, result, output = run_script(script_path)
        print_script_report(script_name, checks, result)

        total_ok += result[0]
        total_checks += result[1]

        if returncode != 0:
            print("- Process exit code indicates runtime error")
            print("- Last output lines:")
            tail = output.strip().splitlines()[-8:]
            for line in tail:
                print(f"  {line}")

    print("\n=== GLOBAL SUMMARY ===")
    print(f"Total checkpoints passed: {total_ok}/{total_checks}")

    if total_ok == total_checks:
        print("Status: PASS")
    else:
        print("Status: FAIL")


if __name__ == "__main__":
    main()

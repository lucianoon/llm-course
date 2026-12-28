"""Valida contratos baratos dos laboratórios do curso.

O comando não baixa modelos nem datasets. Ele verifica a sintaxe de todos os
labs e executa o modo ``--dry-run`` dos scripts acelerados que o oferecem.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DRY_RUN_SCRIPTS = (
    "modulo-05-sft/lab_cuda.py",
    "modulo-06-lora/lab_adapters.py",
    "modulo-09-rl/lab_cuda.py",
    "modulo-10-distillation/lab_cuda.py",
    "modulo-11-inferencia/lab_moe_cuda.py",
    "modulo-11-inferencia/benchmark_vllm.py",
)


def laboratory_scripts() -> list[Path]:
    """Retorna todos os scripts de laboratório na ordem do currículo."""

    scripts = [ROOT / "00-iniciante-zero" / "lab.py"]
    scripts.extend(sorted(ROOT.glob("modulo-*/lab*.py")))
    return scripts


def validate_syntax(scripts: list[Path]) -> list[str]:
    """Retorna erros de sintaxe sem importar dependências dos laboratórios."""

    errors = []
    for script in scripts:
        try:
            ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        except (OSError, SyntaxError) as error:
            errors.append(f"{script.relative_to(ROOT)}: {error}")
    return errors


def validate_dry_runs() -> list[str]:
    """Executa os contratos ``--dry-run`` e retorna erros legíveis."""

    errors = []
    for relative in DRY_RUN_SCRIPTS:
        script = ROOT / relative
        try:
            result = subprocess.run(
                [sys.executable, str(script), "--dry-run"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            errors.append(f"{relative}: {error}")
            continue

        if result.returncode != 0:
            detalhe = result.stderr.strip() or result.stdout.strip()
            errors.append(f"{relative}: saiu com {result.returncode}: {detalhe}")
            continue

        try:
            json.loads(result.stdout)
        except json.JSONDecodeError as error:
            errors.append(f"{relative}: saída não é JSON válido: {error}")
    return errors


CPU_INTEGRATION_LABS = [
    "modulo-01-fundamentos/lab.py",
    "modulo-02-attention/lab.py",
    "modulo-04-dados/lab.py",
    "modulo-06-lora/lab_cpu.py",
    "modulo-07-reasoning/lab_cpu.py",
    "modulo-08-dpo/lab_cpu.py",
    "modulo-10-distillation/lab_cpu.py",
    "modulo-13-rag/lab_cpu.py",
    "modulo-14-avaliacao/lab_cpu.py",
    "modulo-15-agentes/lab_cpu.py",
    "modulo-16-interpretabilidade/lab_cpu.py"
]


def validate_cpu_integration(output: Path) -> int:
    from huggingface_hub import HfApi

    from tools.modelos import REVISOES_FIXADAS

    output.mkdir(parents=True, exist_ok=False)
    report = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "python": sys.version, "platform": platform.platform(), "models": {}, "labs": []}
    api = HfApi()
    for model, revision in REVISOES_FIXADAS.items():
        try:
            actual = api.model_info(model, revision=revision).sha
            report["models"][model] = {"expected": revision, "actual": actual, "status": "PASS" if actual == revision else "FAIL"}
        except Exception as error:  # noqa: BLE001 - qualquer falha de consulta vira BLOCKED no relatório
            report["models"][model] = {"expected": revision, "status": "BLOCKED", "error": str(error)}
    for lab in CPU_INTEGRATION_LABS:
        start = time.monotonic()
        log = output / (Path(lab).parent.name + ".log")
        code = None
        with log.open("w", encoding="utf-8") as stream:
            try:
                code = subprocess.run([sys.executable, str(ROOT / lab)], cwd=ROOT, check=False,
                    stdout=stream, stderr=subprocess.STDOUT, timeout=7200,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}).returncode
                status = "PASS" if code == 0 else "FAIL"
            except (OSError, subprocess.TimeoutExpired) as error:
                stream.write(str(error))
                status = "BLOCKED"
        report["labs"].append({"lab": lab, "status": status, "exit_code": code,
                               "duration_seconds": time.monotonic() - start, "log": log.name})
        (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return int(any(x["status"] != "PASS" for x in [*report["models"].values(), *report["labs"]]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--syntax-only",
        action="store_true",
        help="verifica somente a sintaxe e não executa os modos --dry-run",
    )
    parser.add_argument("--cpu-integration", type=Path, help="executa labs reais e grava evidências operacionais fora de resultados/")
    args = parser.parse_args()
    if args.cpu_integration:
        return validate_cpu_integration(args.cpu_integration)

    scripts = laboratory_scripts()
    errors = validate_syntax(scripts)
    if not args.syntax_only:
        errors.extend(validate_dry_runs())

    if errors:
        print("FALHA na validação dos laboratórios:")
        for error in errors:
            print(f"  - {error}")
        return 1

    dry_runs = 0 if args.syntax_only else len(DRY_RUN_SCRIPTS)
    print(f"OK: {len(scripts)} labs analisados · {dry_runs} dry-runs executados")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

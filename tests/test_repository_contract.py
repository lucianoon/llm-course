"""Contratos estruturais do curso.

Estes testes não executam modelos nem baixam datasets. Eles detectam quebras
de organização que fariam um clone novo perder módulos ou laboratórios.
"""

from __future__ import annotations

# Ruff 0.16.5 oscila a ordenação entre estes módulos com nomes semelhantes.
# O bloco permanece revisado manualmente e a exceção é restrita a este teste.
# ruff: noqa: I001

import ast
import re
from pathlib import Path

from tools.check_docs import check_markdown, check_module_conventions
from tools.modelos import RESOLVIDA_EM_RUNTIME, REVISOES_FIXADAS, resolver_revision
from tools.rag import REVISOES_EMBEDDINGS
from tools.status_evidencias import registros
from tools.validar_resultados import REQUIRED, validate_file
from tools.validate_labs import DRY_RUN_SCRIPTS, laboratory_scripts


ROOT = Path(__file__).resolve().parents[1]
MODULE_RE = re.compile(r"modulo-(\d{2})-")


def _modules() -> list[tuple[int, Path]]:
    modules = []
    for path in ROOT.glob("modulo-*"):
        match = MODULE_RE.match(path.name)
        if match and path.is_dir():
            modules.append((int(match.group(1)), path))
    return sorted(modules)


def test_all_expected_modules_have_teaching_material() -> None:
    modules = _modules()
    assert [number for number, _ in modules] == list(range(1, 20))

    for number, module in modules:
        assert (module / "README.md").is_file(), module
        if number != 12:
            assert (module / "exercicios.md").is_file(), module


def test_every_learning_module_has_a_python_entrypoint() -> None:
    for number, module in _modules():
        if number == 12:
            assert (module / "projeto-template").is_dir(), module
            assert (module / "VALIDACAO.md").is_file(), module
            continue
        scripts = list(module.glob("lab*.py"))
        assert scripts, module


def test_all_laboratory_scripts_parse_without_importing_dependencies() -> None:
    scripts = laboratory_scripts()

    # A new lab is welcome; removing an existing entry should not go unnoticed.
    assert len(scripts) >= 35
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


def test_dry_run_manifest_points_to_existing_scripts() -> None:
    assert len(DRY_RUN_SCRIPTS) == 6
    for relative in DRY_RUN_SCRIPTS:
        script = ROOT / relative
        assert script.is_file(), relative
        assert "--dry-run" in script.read_text(encoding="utf-8")


def test_dependency_security_floors_are_preserved() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires = ["setuptools>=83"]' in pyproject
    assert '"accelerate>=1.15,<2"' in pyproject
    assert 'override-dependencies = ["setuptools>=83"]' in pyproject


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _claimed(pattern: str, text: str) -> set[int]:
    """Números que a documentação declara para uma contagem (ex.: ``(\\d+) labs MLX``)."""
    return {int(valor) for valor in re.findall(pattern, text)}


def test_documented_counts_match_the_repository() -> None:
    # Os testes comparam o número escrito na documentação com o que existe em disco.
    # Mudar a redação em volta não quebra nada; mudar o número sem mudar o repo, sim.
    n_modulos = len(_modules())
    n_labs = len(laboratory_scripts())
    n_mlx = len(list(ROOT.glob("modulo-*/lab_mlx.py")))

    assert _claimed(r"(\d+) módulos", _text("README.md")) == {n_modulos}
    assert _claimed(r"(\d+) scripts de laboratório", _text("README.md")) == {n_labs}
    assert _claimed(r"\*\*(\d+) módulos", _text("FASE-3-MAESTRIA.md")) == {n_modulos}
    assert _claimed(r"(\d+) labs MLX", _text("PLANO-MESTRE.md")) == {n_mlx}


def test_reading_route_points_to_runnable_material() -> None:
    """Cada linha da rota do README aponta para uma pasta que cumpre o que a linha promete."""
    linhas = re.findall(
        r"^\| \d+ \| \[[^\]]+\]\(([^)]+)/\) \|.*\| ([^|]+) \|$",
        _text("README.md"),
        flags=re.MULTILINE,
    )
    assert len(linhas) >= 13, "tabela da rota não foi encontrada no README"

    for pasta, onde_roda in linhas:
        destino = ROOT / pasta
        assert destino.is_dir(), pasta
        if onde_roda.strip() == "CPU":
            # "CPU" só é verdade se existir um lab que não exige Mac nem GPU.
            assert (destino / "lab_cpu.py").is_file() or (destino / "lab.py").is_file(), pasta
        else:
            # Única linha sem lab: o projeto, com template e protocolo de validação.
            assert (destino / "projeto-template").is_dir(), pasta


def test_cross_references_between_tracks_resolve() -> None:
    trilha = _text("TRILHA-ESSENCIAL.md")
    certificacao = _text("TRILHA-CERTIFICACAO-12-SEMANAS.md")

    assert "FASE-3-MAESTRIA.md" in trilha
    assert "modulo-12-projeto/" in trilha
    # Regressão: a trilha já citou módulos 19–21, que nunca existiram.
    assert "19–21" not in trilha
    # A certificação precisa dizer por qual lab de SFT começar, e ele precisa existir.
    assert "lab_cpu.py" in certificacao
    assert (ROOT / "modulo-05-sft" / "lab_cpu.py").is_file()


def test_sft_hardware_claim_is_explicit() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    mapa = (ROOT / "MAPA-MODULOS.md").read_text(encoding="utf-8")
    certificacao = (ROOT / "TRILHA-CERTIFICACAO-12-SEMANAS.md").read_text(encoding="utf-8")
    modulo = (ROOT / "modulo-05-sft" / "README.md").read_text(encoding="utf-8")
    assert "[5 · Supervised Fine-Tuning](modulo-05-sft/)" in readme
    assert "CPU fecha o ciclo" in readme
    assert "CPU fecha o ciclo" in mapa
    assert (ROOT / "modulo-05-sft" / "lab_cpu.py").is_file()
    assert "lab_cpu.py" in certificacao
    assert "Mac Apple Silicon ou GPU NVIDIA" in certificacao
    assert "não é um modelo de produção" in modulo


def test_documentation_has_no_broken_local_references() -> None:
    assert check_markdown() == []


def test_modules_keep_the_minimum_learning_contract() -> None:
    assert check_module_conventions() == []


def test_reproduction_schema_has_required_fields() -> None:
    assert REQUIRED == {
        "experimento",
        "commit",
        "executado_em",
        "comando",
        "python",
        "plataforma",
        "seed",
        "modelos",
        "dados",
        "amostra_n",
        "metricas",
        "observacoes",
    }


def test_model_revision_helper_preserves_explicit_revision() -> None:
    assert RESOLVIDA_EM_RUNTIME == "RESOLVIDA_EM_RUNTIME"
    assert resolver_revision("qualquer/modelo", "abc123") == "abc123"


def test_evidence_status_reads_empty_repository_without_failure(tmp_path: Path) -> None:
    # Diretório temporário: o teste não pode depender de `resultados/` estar vazio,
    # senão a primeira reprodução versionada quebraria o CI.
    assert registros(tmp_path) == []


def test_evidence_status_lists_preserved_records(tmp_path: Path) -> None:
    pasta = tmp_path / "resultados" / "modulo-00" / "lab"
    pasta.mkdir(parents=True)
    (pasta / "20260101-abcdef12.json").write_text(
        '{"experimento": "modulo-00/lab", "amostra_n": 3}', encoding="utf-8"
    )
    (pasta / "corrompido.json").write_text("{", encoding="utf-8")

    itens = registros(tmp_path)

    assert [item["experimento"] for item in itens] == ["modulo-00/lab"]
    assert itens[0]["_arquivo"] == "resultados/modulo-00/lab/20260101-abcdef12.json"


def test_preserved_records_in_repository_are_valid() -> None:
    arquivos = sorted((ROOT / "resultados").rglob("*.json"))
    assert [erro for arquivo in arquivos for erro in validate_file(arquivo)] == []


def _pretrained_calls(script: Path) -> list[tuple[str | None, str | None, int]]:
    """(modelo, revisão, linha) de cada ``X.from_pretrained(...)`` do script.

    Nomes são resolvidos pelas constantes de módulo (``QWEN = "..."``); o que não for
    literal nem constante volta como ``None``.
    """
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    constantes = {
        alvo.id: no.value.value
        for no in tree.body
        if isinstance(no, ast.Assign) and isinstance(no.value, ast.Constant)
        for alvo in no.targets
        if isinstance(alvo, ast.Name) and isinstance(no.value.value, str)
    }

    def valor(no: ast.expr | None) -> str | None:
        if isinstance(no, ast.Constant) and isinstance(no.value, str):
            return no.value
        if isinstance(no, ast.Name):
            return constantes.get(no.id)
        return None

    chamadas = []
    for no in ast.walk(tree):
        if (
            isinstance(no, ast.Call)
            and isinstance(no.func, ast.Attribute)
            and no.func.attr == "from_pretrained"
        ):
            revisao = next((k.value for k in no.keywords if k.arg == "revision"), None)
            modelo = no.args[0] if no.args else next(
                (k.value for k in no.keywords if k.arg == "pretrained_model_name_or_path"), None
            )
            chamadas.append((valor(modelo), valor(revisao), no.lineno))
    return chamadas


def test_cpu_labs_download_models_at_pinned_revisions() -> None:
    """Todo modelo que um lab de CPU baixa do Hub vem de um commit fixado e registrado."""
    labs = sorted(
        [*ROOT.glob("modulo-*/lab.py"), *ROOT.glob("modulo-*/lab_cpu.py")]
    )
    verificadas = 0
    for lab in labs:
        if "import mlx" in lab.read_text(encoding="utf-8"):
            continue  # rota MLX: revisão ainda não fixada (ver EVIDENCIAS.md)
        for modelo, revisao, linha in _pretrained_calls(lab):
            onde = f"{lab.relative_to(ROOT)}:{linha}"
            assert modelo in REVISOES_FIXADAS, f"{onde}: modelo sem revisão registrada"
            assert revisao == REVISOES_FIXADAS[modelo], f"{onde}: revisão diverge do registro"
            verificadas += 1
    assert verificadas >= 20


def test_pinned_revisions_are_full_commit_hashes() -> None:
    for modelo, revisao in REVISOES_FIXADAS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", revisao), modelo
    for modelo, revisao in REVISOES_EMBEDDINGS.items():
        assert REVISOES_FIXADAS[modelo] == revisao, modelo


def test_pretrained_keyword_and_missing_revision(tmp_path: Path) -> None:
    script = tmp_path / "lab.py"
    script.write_text('AutoModel.from_pretrained(pretrained_model_name_or_path="gpt2")\n', encoding="utf-8")
    assert _pretrained_calls(script) == [("gpt2", None, 1)]

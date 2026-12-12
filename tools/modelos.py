"""Helpers para fixar revisões de modelos do Hugging Face."""

from __future__ import annotations

RESOLVIDA_EM_RUNTIME = "RESOLVIDA_EM_RUNTIME"

# Revisões imutáveis (commit no Hub) dos modelos que os labs de CPU baixam. É o registro
# central: cada lab repete o SHA numa constante local, para ser legível sem importar nada,
# e tests/test_repository_contract.py garante que as duas pontas não divergem.
# Para atualizar: troque o SHA aqui e nos labs, reexecute o lab e registre em resultados/.
REVISOES_FIXADAS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
}


def resolver_revision(modelo: str, revisao: str = RESOLVIDA_EM_RUNTIME) -> str:
    """Retorna uma revisão fornecida pelo usuário ou resolve a revisão atual uma vez."""

    if revisao != RESOLVIDA_EM_RUNTIME:
        return revisao
    from huggingface_hub import model_info

    resolvida = model_info(modelo).sha
    if not resolvida:
        raise RuntimeError(f"não foi possível resolver a revisão imutável de {modelo}")
    return resolvida

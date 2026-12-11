# Guia de padrões Python (project-agnostic)

Este documento descreve **padrões de implementação reais** usados nos demos Python do monorepo `tech-demos`, para que você possa replicá-los em **outros repositórios** com o seu agente de codificação. Os exemplos citam caminhos deste monorepo; o texto e as regras são independentes de produto.

**Fontes analisadas:**

| App | Branch / local | Papel no guia |
|-----|----------------|---------------|
| `apps/legalone-mcp/` | `main` + `AGENTS.md` em `cursor/legalone-mcp-agents-md-2991` (PR #3) | FastMCP + Playwright, contratos Pydantic, demo mode |
| `apps/memo/` | `cursor/memo-demo-0ba5` (PR #4) | Gradio, vendor upstream, config por funções/dataclass, demo fallback |
| `apps/unsloth-gguf-training/` | `cursor/unsloth-gguf-training-262f` (PR #5) | CLI argparse, dry-run honesto, extras GPU, hardware detect |
| Raiz | `AGENTS.md` | Contexto monorepo (Bun vs Python self-contained) |

O esqueleto executável está em `docs/python-patterns/skeleton/`. O template para agentes é `docs/python-patterns/AGENTS.template.md`. No monorepo, o skill Cursor **python-quality-gate** (`.cursor/skills/python-quality-gate/SKILL.md`) combina esses padrões (Fase 1) com o gate de qualidade (Fase 2).

---

## Sumário

1. [Filosofia geral](#1-filosofia-geral)
2. [Layout do repositório e empacotamento](#2-layout-do-repositório-e-empacotamento)
3. [Camadas e fronteiras de módulo](#3-camadas-e-fronteiras-de-módulo)
4. [Configuração](#4-configuração)
5. [Tipagem e modelos de dados](#5-tipagem-e-modelos-de-dados)
6. [Erros e falha honesta](#6-erros-e-falha-honesta)
7. [Segredos e credenciais](#7-segredos-e-credenciais)
8. [Injeção de dependência e testabilidade](#8-injeção-de-dependência-e-testabilidade)
9. [CLI, servidor MCP e UI](#9-cli-servidor-mcp-e-ui)
10. [Logging](#10-logging)
11. [Testes, smoke scripts e modos offline](#11-testes-smoke-scripts-e-modos-offline)
12. [Documentação: README, PLAN, tabelas de fidelidade](#12-documentação-readme-plan-tabelas-de-fidelidade)
13. [Nomenclatura, docstrings e comentários](#13-nomenclatura-docstrings-e-comentários)
14. [Ferramentas (pytest e o que não está nos apps)](#14-ferramentas-pytest-e-o-que-não-está-nos-apps)
15. [Checklist para um projeto novo](#15-checklist-para-um-projeto-novo)
16. [Referência cruzada por app](#16-referência-cruzada-por-app)

---

## 1. Filosofia geral

Os três demos Python compartilham ideias centrais:

- **App autocontido** com `pyproject.toml`, `pip install -e .`, entry point documentado (monorepo: tudo sob `apps/<slug>/`; em repo novo, mesma disciplina na raiz).
- **Contratos estruturados** (Pydantic) na fronteira agente/CLI, não strings soltas.
- **Modo demo ou dry-run** com nome explícito no payload (`demo_mode`, `mode: dry_run`) para CI, smoke e PRs sem GPU/browser.
- **Falha honesta**: dry-run **não** inventa loss ou métricas de qualidade (ver README do unsloth: *"does not report fake loss or eval scores"*).
- **`PLAN.md` antes de implementar** — objetivo, MVP de usuário único, fora de escopo, fatias verticais (`apps/legalone-mcp/PLAN.md`, `apps/memo/PLAN.md` no branch memo).

No monorepo, a raiz `AGENTS.md` manda Bun para demos JS; apps Python seguem README próprio com venv e pip.

---

## 2. Layout do repositório e empacotamento

### 2.1 Estrutura típica (padrão dos apps, não `src/`)

Os apps em produção no monorepo usam pacotes **no mesmo nível** que `pyproject.toml`, não layout `src/`:

```text
apps/<slug>/
  PLAN.md
  README.md
  pyproject.toml
  .gitignore
  <domínio>/           # ex.: legalone/, memo_lab/, unsloth_gguf_lab/
  <slug>_mcp/            # opcional: legalone_mcp/
  app.py                 # opcional: entry Gradio (memo, unsloth)
  scripts/
  tests/
  data/
```

**Recomendação (fora do monorepo):** layout `src/<package>/` reduz imports acidentais do cwd; o esqueleto em `docs/python-patterns/skeleton/` usa `src/` de propósito.

### 2.2 `pyproject.toml` — pontos comuns

| Campo | Padrão observado | Exemplo |
|-------|------------------|---------|
| `requires-python` | `>=3.11` | Todos os três apps |
| `build-backend` | `setuptools.build_meta` | `legalone-mcp`, `memo-lab`, `unsloth-gguf-lab` |
| `[project.scripts]` | Comando estável | `legalone-mcp`, `memo-lab`, `unsloth-gguf` |
| `[project.optional-dependencies]` | `dev` com pytest; GPU separado | `unsloth`: `gpu`, `inference`, `dev` |
| `[tool.setuptools.packages.find]` | `where = ["."]`, `include = ["pacote*"]` | legalone, memo |
| `[tool.pytest.ini_options]` | `testpaths = ["tests"]` | legalone, unsloth |

Trecho canônico (legalone):

```toml
[project.scripts]
legalone-mcp = "legalone_mcp.server:main"

[project.optional-dependencies]
dev = ["pytest>=8.0.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Extras GPU (unsloth) — dependências pesadas **opcionais**:

```toml
[project.optional-dependencies]
gpu = ["unsloth", "torch>=2.4.0", "..."]
inference = ["llama-cpp-python>=0.3.0"]
dev = ["pytest>=8.0.0"]
```

### 2.3 Entry points

- **MCP stdio:** função `main()` que chama `mcp.run()` — `apps/legalone-mcp/legalone_mcp/server.py`.
- **CLI:** `main(argv) -> int`, JSON no stdout — `unsloth_gguf_lab/cli.py`.
- **Gradio:** `app.py` com `def main(): gr.Blocks(...).launch()` e script `memo-lab = "app:main"`.

---

## 3. Camadas e fronteiras de módulo

### 3.1 Direção de dependência

```
interface (MCP / CLI / Gradio)
    → orchestration (flows / training runners / synthesis orchestrator)
        → domain helpers (models, metrics, dataset)
            → I/O (browser, arquivos, subprocess upstream, torch/unsloth)
```

| App | Superfície | Orquestração | I/O |
|-----|------------|--------------|-----|
| legalone | `legalone_mcp/server.py` | `legalone/flows.py` | `legalone/browser.py`, Playwright |
| memo | `app.py` | `memo_lab/synthesis/`, `training/lora_runner.py` | vendor subprocess, HF |
| unsloth | `cli.py`, `app.py` | `train.py`, `export_module.py` | Unsloth, llama.cpp |

**Regra:** decoradores `@mcp.tool()` e parsers `argparse` ficam na camada fina; Playwright não aparece duplicado em cada tool.

### 3.2 Módulos de suporte transversais

- **`config.py`** — settings (ver seção 4).
- **`models.py`** — contratos Pydantic (legalone).
- **`selectors.py`** — locators + env overrides (legalone).
- **`demo.py` / `demo_fallback.py` / `dry_run.py`** — paralelos determinísticos do caminho real.
- **`upstream.py`** (memo) — paths do vendor + `sys.path` (ver seção 11).

### 3.3 Pacote MCP separado do domínio

`legalone/` (domínio) vs `legalone_mcp/` (adapter MCP). Mesmo padrão documentado no `AGENTS.md` do branch legalone.

Snippet canônico — tool fina:

```python
@mcp.tool()
async def legalone_status() -> dict[str, Any]:
    if _is_demo():
        return demo_data.demo_status().model_dump()
    result = await flows.get_status()
    return result.model_dump()
```

---

## 4. Configuração

### 4.1 pydantic-settings (legalone, unsloth)

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LEGALONE_", extra="ignore")
    base_url: str = Field(default="https://example.com", description="...")
    demo: bool = Field(default=False)

@lru_cache
def get_settings() -> Settings:
    return Settings()
```

Unsloth adiciona `env_file=".env"`, validadores Pydantic (`export_quantization`, `offload_layers`) e paths padrão relativos ao app:

```python
APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = APP_ROOT / "data" / "sample_finetune.jsonl"
```

Função auxiliar que mescla env explícito:

```python
def settings_from_env() -> LabSettings:
    dry = os.environ.get("UNSLOTH_GGUF_DRY_RUN", "").lower() in {"1", "true", "yes"}
    return LabSettings(dry_run=dry)
```

### 4.2 Config por funções e dataclass (memo)

`apps/memo/memo_lab/config.py` (branch memo) **não** usa `BaseSettings` para tudo; usa:

- Constantes de path (`PACKAGE_ROOT`, `DEFAULT_DATA_DIR`).
- Funções booleanas com parsing uniforme: `demo_mode_enabled()`, `tiny_mode_enabled()`, `allow_cpu_train()`.
- `@dataclass(frozen=True) class LlmEndpoints` para URLs/keys de synthesis e executive.
- Fallback de env: `MEMO_SYNTH_*` → `OPENAI_*`.

Snippet:

```python
def demo_mode_enabled() -> bool:
    value = os.environ.get("MEMO_DEMO_MODE", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}

@dataclass(frozen=True)
class LlmEndpoints:
    base_url: str
    api_key: str
    model: str
```

**Quando usar qual:** Pydantic-settings para apps com muitos campos tipados e validação; funções + dataclass quando o config é um conjunto pequeno de flags e endpoints LLM.

### 4.3 Prefixos de ambiente (tabela)

| App | Prefixo | Flags demo/offline |
|-----|---------|---------------------|
| legalone | `LEGALONE_` | `LEGALONE_DEMO=1` |
| memo | `MEMO_` | `MEMO_DEMO_MODE=1` |
| unsloth | `UNSLOTH_GGUF_` | `UNSLOTH_GGUF_DRY_RUN=1` ou auto |

Seletores DOM (legalone) usam prefixo próprio `LEGALONE_SEL_*` em `selectors.py`, fora do `Settings`.

### 4.4 Singleton em cache e testes

Sempre que `get_settings()` usa `@lru_cache`, testes devem chamar `get_settings.cache_clear()` em fixture `autouse` — ver `tests/test_credentials.py` e `tests/test_demo_mode.py` no legalone.

---

## 5. Tipagem e modelos de dados

### 5.1 Pydantic na fronteira

- Respostas de tools: `StatusResponse`, `SearchResponse`, etc. (`legalone/models.py`).
- Campos opcionais e enums: `SessionState`, `CredentialAction`.
- Flag `demo_mode: bool` nas respostas quando aplicável.

### 5.2 Contrato `NeedsCredentials`

Modelo dedicado quando faltam segredos — **não** exceção:

```python
class NeedsCredentials(BaseModel):
    status: str = "needs_credentials"
    message: str
    host_instructions: str
    fields: list[dict[str, str]] = Field(default_factory=lambda: [...])

    def model_dump_for_tool(self) -> dict[str, Any]:
        return self.model_dump()
```

No servidor:

```python
outcome = await flows.perform_login(...)
if isinstance(outcome, NeedsCredentials):
    return outcome.model_dump_for_tool()
return outcome.model_dump()
```

O esqueleto em `skeleton/` generaliza como `NeedsApiKey`.

### 5.3 dataclass para relatórios internos (unsloth)

`HardwareReport` e `EvalSummary` são `@dataclass(frozen=True)` — dados internos, serializados com `__dict__` no CLI JSON quando necessário.

### 5.4 Union como contrato de retorno

`perform_login(...) -> LoginResponse | NeedsCredentials` documenta no tipo que o chamador deve fazer `isinstance`.

---

## 6. Erros e falha honesta

### 6.1 Respostas de negócio vs exceções

- **Não logado:** `SearchResponse` com `hits=[]` e `message="Not logged in..."` (`flows.py`) — agente lê JSON estruturado.
- **Seletor ausente:** mensagem explicando env `LEGALONE_SEL_SEARCH`, não stack trace para o host MCP.
- **Gradio:** `raise gr.Error("Run synthesis first.")` para erro de usuário (`app.py` memo).

### 6.2 Best-effort no browser

Loops em marcadores de login com `except Exception: continue` e comentário `# noqa: BLE001` — seletor inválido por tenant não derruba o processo (`flows.get_status`).

### 6.3 Dry-run sem métricas falsas

`run_dry_eval` define `exact_match_rate: None`, `mean_token_f1: None` e mensagem clara (`dry_run.py`). Comentário do módulo: *"CPU-safe pipeline steps without claiming trained-model quality"*.

### 6.4 Vendor ausente

`assert_vendor_present()` levanta `FileNotFoundError` com path e ponteiro para `THIRD_PARTY.md` (memo) — falha rápida em clone incompleto.

---

## 7. Segredos e credenciais

### 7.1 Ordem de resolução (legalone)

Tool args → `settings.user` / `settings.password` → `NeedsCredentials`.

### 7.2 Logging

`logger.info("Opening ... (credentials supplied via tool/env, not logged).")` — nunca o valor da senha.

### 7.3 Persistência de sessão

Playwright `storage_state` em `.legalone/storage_state.json` — gitignored; tratado como segredo (cookies).

### 7.4 MCP host

`FastMCP(..., instructions=...)` repete o loop de re-prompt (`legalone_mcp/server.py`). README mostra JSON de exemplo **sem** senha no config.

### 7.5 OpenAI / synthesis (memo)

` synthesis_configured()` checa `api_key` e `base_url`; demo mode evita exigir keys. `apply_synth_env()` usa `setdefault` para propagar vars ao subprocess upstream.

---

## 8. Injeção de dependência e testabilidade

### 8.1 Parâmetros opcionais de sessão

```python
async def get_status(session: BrowserSession | None = None) -> StatusResponse:
    browser = session or get_browser_session()
```

Permite no futuro injetar fake session; testes atuais focam demo e credentials sem browser.

### 8.2 Settings e hardware injetáveis

```python
def run_training(settings: LabSettings, progress_cb=..., hw: HardwareReport | None = None) -> dict:
    hw = hw or detect_hardware(force_dry_run=settings.dry_run)
```

`run_dry_train(settings, hw)` aceita hardware fixo em testes.

### 8.3 Estado Gradio

`STATE: dict[str, object]` em `app.py` — estado de wizard em memória; explícito e simples para demo single-user.

### 8.4 Fakes paralelos, não mocks pesados

- `legalone/demo.py` — mesmas shapes que flows reais.
- `memo_lab/demo_fallback.DemoMemory` — treino heurístico offline.
- `dry_run.py` — manifest JSON em disco em vez de simular Unsloth.

---

## 9. CLI, servidor MCP e UI

### 9.1 FastMCP (legalone)

- `logging.basicConfig` só no entry do servidor.
- Tools `async`, retorno `dict[str, Any]`.
- `main()` loga se demo está ativo antes de `mcp.run()`.

### 9.2 argparse (unsloth)

- Subcomandos: `hardware`, `train`, `export`, `eval`, `chat`.
- `_add_common()` DRY para flags compartilhados.
- `_settings_from_args(ns)`: `base.model_dump()` + override por flags CLI.
- Saída: `print(json.dumps(result, indent=2))`.

Snippet:

```python
def _settings_from_args(ns: argparse.Namespace) -> LabSettings:
    base = settings_from_env()
    data = base.model_dump()
    for key, value in vars(ns).items():
        if key in data and value is not None and key not in {"command", ...}:
            data[key] = value
    return LabSettings(**data)
```

### 9.3 Gradio (memo, unsloth)

- Banner markdown quando demo/dry-run (`_banner()` em memo).
- `progress=gr.Progress()` delegado a pipelines longos.
- Branch explícito `if demo_mode_enabled():` antes do caminho “oficial”.

### 9.4 Import tardio de GPU

`train.py` importa `unsloth` **dentro** de `load_gguf_model` / `run_training` após ramo dry-run — permite `pytest` na CPU sem instalar GPU extras.

---

## 10. Logging

| Onde | Padrão |
|------|--------|
| Biblioteca | `logger = logging.getLogger(__name__)` |
| MCP server | `basicConfig` uma vez + `logger = logging.getLogger("legalone_mcp")` |
| Browser | log ao salvar `storage_state` (path only) |

Níveis: INFO para lifecycle; `logger.exception` só em shutdown best-effort (`browser.close`).

---

## 11. Testes, smoke scripts e modos offline

### 11.1 O que é testado

| App | Testes típicos |
|-----|----------------|
| legalone | Demo helpers; `perform_login` → `NeedsCredentials`; cache settings |
| memo | Flags de config; vendor presente; import upstream + prompt utils |
| unsloth | `planned_load_kwargs`; dry train escreve manifest; dataset/config/metrics/hardware |

### 11.2 Fakes vs mocks

Preferência por **caminhos demo/dry-run reais** e chamadas diretas a `flows` / `demo.py`. Sem `unittest.mock` nos testes citados do legalone/memo/unsloth.

### 11.3 Offline / sem GPU

- `LEGALONE_DEMO=1` — sem Chromium nos testes padrão.
- `MEMO_DEMO_MODE` + cached JSON + `scripts/smoke_test.py` sem GPU.
- `UNSLOTH_GGUF_DRY_RUN` + testes de manifest.

### 11.4 Smoke scripts

**legalone** — define env **antes** do import:

```python
os.environ.setdefault("LEGALONE_DEMO", "1")
from legalone_mcp.server import legalone_status, ...
```

**memo** — valida vendor, corpus export, schema do cache.

### 11.5 asyncio em teste sync

`asyncio.run(flows.perform_login(...))` em teste pytest sync (`test_credentials.py`) — padrão aceito no repo.

---

## 12. Documentação: README, PLAN, tabelas de fidelidade

### 12.1 PLAN.md

Estrutura repetida:

- **Goal** (uma frase).
- **Single-user MVP** / in scope.
- **Explicitly out of scope**.
- **Tasks** em fatias verticais ou tabela stack.
- **Deferred**.

### 12.2 README

- Install com venv + `pip install -e ".[dev]"` (+ `playwright install` quando couber).
- Tabela de variáveis de ambiente.
- Comando run (MCP, CLI, Gradio).
- Exemplo JSON de credencial prompting (legalone).

### 12.3 Tabelas de fidelidade

**memo** (README no branch): compara paper/repo oficial vs app (Generator, Memory SFT, Executive, eval).

**unsloth**: compara guia Unsloth vs demo (Desktop vs CLI+Gradio, default 4B vs 8GB example, eval toy).

Uso: deixa claro o que é reprodução fiel vs atalho de demo — alinhado à “falha honesta”.

### 12.4 AGENTS.md por app

O `AGENTS.md` do legalone (branch PR #3) é meta-documentação do padrão FastMCP+Playwright; use `AGENTS.template.md` desta pasta para novos repos.

---

## 13. Nomenclatura, docstrings e comentários

### 13.1 Nomes

- Pacotes: `snake_case` (`memo_lab`, `unsloth_gguf_lab`).
- MCP: sufixo `_mcp` + tools com prefixo (`legalone_search`).
- Env: `PREFIX_SNAKE` alinhado ao `env_prefix`.

### 13.2 Docstrings

- Módulos: uma linha do propósito (`"""Training and inference configuration."""`).
- Classes Pydantic/dataclass: o que representam.
- Tools MCP: propósito + notas de segurança no `legalone_login`.

### 13.3 Comentários `TODO`

Marcam divergência de tenant/rota: `flows.perform_open`, `selectors.py`, SSO em `perform_login`.

### 13.4 Idioma

Docstrings e comentários nos apps estão em **inglês**; README memo/unsloth misturam PT/EN conforme audiência; este guia segue PT-BR para o Daniel.

---

## 14. Ferramentas e quality gate (obrigatório no monorepo)

Após o merge do gate de qualidade (`cursor/python-quality-gate-c222`), **cada app Python** em `apps/<slug>/` (e o `docs/python-patterns/skeleton/`) deve passar **100%** em quatro comandos, a partir da raiz do projeto:

1. `uv run pytest -n auto -x -vv`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`

### 14.1 Loop e regras anti-enfraquecimento

- Rodar os quatro → corrigir causa raiz → **repetir os quatro desde o início** até tudo verde.
- Proibido: apagar testes, `xfail`, `# noqa` / `# type: ignore` em massa, afrouxar `[tool.ruff]` / `[tool.ty]`, excluir código da app para “passar”.
- Supressão pontual só com comentário de uma linha explicando falso positivo ou código vendored.

A raiz `AGENTS.md` e o skill **python-quality-gate** documentam o mesmo fluxo (Fase 1 = padrões em `docs/python-patterns/AGENTS.template.md`; Fase 2 = quatro checks).

### 14.2 Dependências de desenvolvimento (`uv`)

Em `[dependency-groups] dev` e `[project.optional-dependencies] dev`:

```toml
dev = [
    "pytest>=8.0.0",
    "pytest-xdist>=3.6.0",
    "ruff>=0.9.0",
    "ty>=0.0.1a25",
]

[tool.uv]
default-groups = ["dev"]
```

Exemplo real: `apps/legalone-mcp/pyproject.toml`, `apps/memo/pyproject.toml`.

### 14.3 Configuração mínima ruff / pytest / ty

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
target-version = "py311"
line-length = 100
exclude = [".venv", "build", "dist"]

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "UP", "B"]

[tool.ruff.lint.isort]
known-first-party = ["seu_pacote"]
```

Para vendored code (memo): `[tool.ty.src] exclude = ["vendor/**", ...]` e `extra-paths` em `[tool.ty.environment]` — ver `apps/memo/pyproject.toml`.

### 14.4 Sincronização skill ↔ template

O arquivo `.cursor/skills/python-quality-gate/references/python-patterns.md` é cópia de `docs/python-patterns/AGENTS.template.md`. Após editar o template, rode:

```bash
scripts/sync-python-patterns-ref.sh
```

---

## 15. Checklist para um projeto novo

1. **Criar `PLAN.md`** — goal, MVP, outs, fatias verticais.
2. **`pyproject.toml`** — `requires-python >=3.11`, setuptools, `[project.scripts]`, `uv` + extra/group `dev` (pytest, pytest-xdist, ruff, ty) e blocos `[tool.ruff]` / `[tool.ty]` quando necessário.
3. **`.gitignore`** — venv, `.env`, artefatos de sessão/checkpoint (copiar ideias de `apps/legalone-mcp/.gitignore`).
4. **`config.py`** — escolher pydantic-settings ou funções+dataclass; prefixo env único; `get_settings.cache_clear()` documentado para testes.
5. **`models.py`** — respostas Pydantic + modelo `NeedsCredentials` se houver segredos.
6. **`demo.py` / `dry_run.py`** — payloads rotulados, sem métricas falsas.
7. **Camada orquestração** — `flows.py` ou `service.py` sem FastMCP/argparse.
8. **Camada interface** — MCP, CLI ou Gradio fino.
9. **Testes** — demo/dry-run + contrato de credenciais; `tests/` mínimo.
10. **`scripts/smoke_*.py`** — mesmo caminho que produção com env demo setado antes de imports.
11. **`README.md`** — install, env table, run; **fidelity table** se houver upstream/paper.
12. **`AGENTS.md`** — copiar/adaptar `docs/python-patterns/AGENTS.template.md`.
13. **Validar** — os **quatro comandos** do quality gate com `uv` (e smoke script).
14. **Sincronizar** — se alterou `AGENTS.template.md`, rode `scripts/sync-python-patterns-ref.sh`.

---

## 16. Referência cruzada por app

### legalone-mcp (`main`)

| Tópico | Arquivo |
|--------|---------|
| Settings | `legalone/config.py` |
| Models / NeedsCredentials | `legalone/models.py` |
| Flows | `legalone/flows.py` |
| Browser | `legalone/browser.py` |
| Selectors | `legalone/selectors.py` |
| Demo | `legalone/demo.py` |
| MCP server | `legalone_mcp/server.py` |
| Tests | `tests/test_demo_mode.py`, `tests/test_credentials.py` |
| Smoke | `scripts/smoke_demo.py` |
| Pattern AGENTS | branch `cursor/legalone-mcp-agents-md-2991` → `apps/legalone-mcp/AGENTS.md` |

### memo (`cursor/memo-demo-0ba5`)

| Tópico | Arquivo |
|--------|---------|
| Config | `memo_lab/config.py` |
| Vendor | `memo_lab/upstream.py` |
| Demo fallback | `memo_lab/demo_fallback.py` |
| UI | `app.py` |
| Tests | `tests/test_config.py`, `tests/test_upstream.py` |
| Smoke | `scripts/smoke_test.py` |
| Fidelity | `README.md` seção Fidelity table |

### unsloth-gguf-training (`cursor/unsloth-gguf-training-262f`)

| Tópico | Arquivo |
|--------|---------|
| Settings + validators | `unsloth_gguf_lab/config.py` |
| Dry-run | `unsloth_gguf_lab/dry_run.py` |
| Hardware | `unsloth_gguf_lab/hardware.py` |
| Train branch | `unsloth_gguf_lab/train.py` |
| CLI | `unsloth_gguf_lab/cli.py` |
| Metrics | `unsloth_gguf_lab/metrics.py` |
| Tests | `tests/test_dry_run.py`, etc. |

---

## Snippets canônicos (cola rápida)

**Settings singleton:**

```python
@lru_cache
def get_settings() -> Settings:
    return Settings()
```

**Gate demo no MCP:**

```python
def _is_demo() -> bool:
    return get_settings().demo
```

**Demo module paralelo:**

```python
def demo_status() -> StatusResponse:
    return StatusResponse(state=SessionState.DEMO, demo_mode=True, ...)
```

**Detect hardware / dry-run:**

```python
if hw.mode == "dry_run":
    return run_dry_train(settings, hw)
```

**Memo demo flag:**

```python
def demo_mode_enabled() -> bool:
    value = os.environ.get("MEMO_DEMO_MODE", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}
```

**Fixture pytest settings:**

```python
@pytest.fixture(autouse=True)
def _clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEGALONE_DEMO", raising=False)
    get_settings.cache_clear()
```

---

*Documento gerado a partir do código nos paths citados; melhorias de tooling (ruff/mypy) marcadas como recomendação onde não há precedente nos apps.*
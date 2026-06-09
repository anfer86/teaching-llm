# Entendendo LLMs por dentro

Você já usou o ChatGPT, o Copilot, ou algum assistente com IA. Mas o que acontece
de verdade quando você digita uma pergunta e a resposta vai aparecendo na tela?

Este tutorial desmonta esse processo em quatro partes, com código que você pode
rodar e modificar. A ideia não é estudar a matemática de transformers — é entender
as entradas, as saídas, e o que acontece entre elas.

---

## A jornada de um texto

```
Você digita um texto
        |
        v
  [ Tokenizador ]   — converte texto em uma lista de números inteiros/IDs
        |
        v
  [   Modelo    ]   — um transformer que "lê" todos os tokens anteriores
        |             e produz uma distribuição de probabilidade de IDs de saída
        v
  [ Amostragem  ]   — escolhe o próximo token com base nessa distribuição
        |               (aqui entra a temperatura)
        v
  Repete até gerar um token de fim
        |
        v
  [ Tokenizador ]   — converte os IDs de volta para texto
        |
        v
A resposta aparece na sua tela
```

Cada script explora uma camada dessa jornada.

---

## Por que isso importa?

Entender esse processo muda como você usa e confia em LLMs.

- **Por que o modelo erra contas?** Porque ele vê números como pedaços de texto,
  não como valores. `1234` não é o número 1234 — são os tokens `123` e `4`.

- **Por que respostas em inglês saem melhores?** O vocabulário foi construído a
  partir de um corpus dominado por inglês. Cada palavra em português usa mais tokens,
  o que significa mais custo e, em geral, pior qualidade.

- **Por que o modelo às vezes "alucina" com tanta confiança?** Porque ele não
  está buscando a verdade — está escolhendo o próximo token mais provável. Se os
  tokens mais prováveis formam uma frase errada, ele a gera com 100% de certeza.

- **Qual temperatura usar para matemática?** Zero. Sempre. A razão você vai ver
  no script 04.

---

## Scripts

| Script | O que faz |
|--------|-----------|
| `01_tokenization.py` | Mostra como texto vira tokens — com cores, tabelas e comparação EN vs PT |
| `02_completion_basic.py` | Faz a primeira chamada à API e mostra o JSON bruto, o SDK e o streaming |
| `03_logprobs.py` | Exibe as probabilidades de cada token gerado — a "mente" do modelo aberta |
| `04_temperature.py` | Mostra como a temperatura muda a distribuição de probabilidades na prática |

---

## Setup

### 1. Instalar dependências

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configurar a chave

Copie `.env.example` para `.env` e preencha:

```
OPENROUTER_API_KEY=sk-or-v1-...
DEFAULT_MODEL=openai/gpt-4o-mini
```

O script `01_tokenization.py` não precisa de chave — roda só com `tiktoken`.
Os demais usam a API do OpenRouter.

### 3. Rodar

```bash
# Windows (necessário para caracteres especiais)
$env:PYTHONUTF8="1"

python 01_tokenization.py
python 02_completion_basic.py
python 03_logprobs.py
python 04_temperature.py
```

---

## Personalizando os exemplos

Cada script tem uma seção marcada no topo onde você pode trocar os textos e prompts:

- **01**: variável `EXEMPLOS` — pares de (título, texto, explicação)
- **03**: variável `DEMOS` — pares de (título, prompt)
- **04**: variáveis `PROMPT_DETERMINISTICO` e `PROMPT_CRIATIVO`

---

## Dependências

| Pacote | Para que serve |
|--------|----------------|
| `tiktoken` | Tokenizador do GPT — funciona offline, sem API |
| `openai` | SDK que se conecta ao OpenRouter com a mesma interface |
| `rich` | Tabelas coloridas e painéis no terminal |
| `python-dotenv` | Lê o arquivo `.env` para não expor a chave no código |

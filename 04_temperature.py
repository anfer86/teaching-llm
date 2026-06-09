"""
04 - Temperatura: controlando a aleatoriedade na escolha de tokens

No script 03 vimos que o modelo tem uma distribuição de probabilidades
para cada token. A temperatura modifica essa distribuição antes de sortear:

  T baixa  -> pico mais alto -> modelo escolhe quase sempre o mais provável
  T = 1.0  -> distribuição original (padrão)
  T alta   -> distribução mais plana -> tokens improváveis ganham mais chance

Aqui vamos ver isso na prática: primeiro mostramos os candidatos,
depois rodamos uma vez em cada temperatura e observamos o que muda.
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os
import math
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich import box

load_dotenv()

API_KEY  = os.environ["OPENROUTER_API_KEY"]
MODEL    = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
BASE_URL = "https://openrouter.ai/api/v1"

console = Console()
client  = OpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = "You are a helpful autocompletion assistant. Predict the next token for the given prompt."

# =================================================================
# CONFIGURAÇÃO — modifique para explorar diferentes prompts
# =================================================================
DEMOS = [
    (
        "Resposta determinística — capital da França",
        "A capital da França é",
        "Vimos no script 03 que 'Paris' tem quase 100% de probabilidade.\n"
        "Palpite: a temperatura vai conseguir mudar isso?",
    ),
    (
        "Resposta disputada — o melhor do futebol (PT)",
        "O melhor jogador da história do futebol é",
        "Vimos no script 03 que 'Pel' tem ~94% — mas Messi e Maradona\n"
        "existem como alternativas com probabilidades menores.\n"
        "Com temperatura alta, eles conseguem aparecer?",
    ),
    (
        "Viés de treino — a mesma pergunta em inglês (EN)",
        "The greatest football player in history is",
        "A mesma pergunta, agora em inglês.\n"
        "Em português, o corpus favorecia claramente um jogador.\n"
        "Em inglês, o corpus é diferente — a distribuição muda?",
    ),
]

TEMPERATURAS   = [0.0, 0.5, 1.0, 1.5, 2.0]
TOP_N          = 8   # candidatos a mostrar na distribuição base
MAX_TOKENS     = 10  # tokens de saída por execução
# =================================================================


def logprob_to_prob(logprob: float) -> float:
    return math.exp(logprob)


def prob_bar(prob: float, width: int = 18) -> str:
    filled = round(prob * width)
    return "█" * filled + "░" * (width - filled)


def mostrar_distribuicao(prompt: str) -> None:
    """Mostra os TOP_N candidatos para o 1o token em T≈0 (o modelo no seu estado mais determinístico)."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1,
        temperature=0.01,   # proxy para T=0: distribuição mais concentrada possível
        logprobs=True,
        top_logprobs=TOP_N,
    )
    top = sorted(
        response.choices[0].logprobs.content[0].top_logprobs,
        key=lambda x: x.logprob,
        reverse=True,
    )
    chosen = response.choices[0].logprobs.content[0].token

    table = Table(
        title="Candidatos para o 1o token em T=0 (estado mais determinístico)",
        box=box.SIMPLE_HEAVY,
    )
    table.add_column("Token",        style="white",  min_width=14)
    table.add_column("Prob (T=0)",   justify="right", style="cyan")
    table.add_column("Distribuição", min_width=20)

    for t in top:
        prob   = logprob_to_prob(t.logprob)
        is_top = t.token == chosen
        label  = repr(t.token) + ("  <- escolhido em T=0" if is_top else "")
        bar    = f"[green]{prob_bar(prob)}[/green]" if is_top else f"[dim]{prob_bar(prob)}[/dim]"
        table.add_row(label, f"{prob:.2%}", bar, style="bold green" if is_top else "")

    console.print(table)
    console.print(
        "[dim]As alternativas existem — só têm probabilidade muito baixa em T=0.\n"
        "A temperatura vai dar mais chance a elas.[/dim]\n"
    )


def mostrar_por_temperatura(prompt: str) -> None:
    """Uma linha por temperatura: qual token foi escolhido e o texto gerado."""
    table = Table(
        title="O que o modelo gera em cada temperatura (1 execução)",
        box=box.SIMPLE_HEAVY,
    )
    table.add_column("Temperatura", justify="center", style="bold yellow", min_width=11)
    table.add_column("1o token",    style="cyan",  min_width=12)
    table.add_column("Texto gerado", style="white")

    for temp in TEMPERATURAS:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=MAX_TOKENS,
            temperature=max(temp, 0.01),
            logprobs=True,
            top_logprobs=1,
        )
        first_token = resp.choices[0].logprobs.content[0].token
        full_text   = resp.choices[0].message.content.strip()
        table.add_row(str(temp), repr(first_token), full_text)

    console.print(table)


def mostrar_demo(titulo: str, prompt: str, contexto: str) -> None:
    console.rule(titulo)
    console.print(f'\n[dim]Prompt:[/dim] "{prompt}"\n')
    console.print(f"[dim]{contexto}[/dim]\n")
    mostrar_distribuicao(prompt)
    console.print(
        "\n[dim]Agora rodamos o mesmo prompt uma vez em cada temperatura\n"
        "e observamos qual token foi escolhido e o que o modelo gerou:[/dim]\n"
    )
    mostrar_por_temperatura(prompt)
    console.print()


# -----------------------------------------------------------------
# Demo principal
# -----------------------------------------------------------------
if __name__ == "__main__":
    console.rule("[bold]04 — Temperatura[/bold]")
    console.print(
        "\nNo script 03 vimos os candidatos que o modelo considera a cada passo.\n"
        "Mas quem decide qual deles é escolhido?\n\n"
        "A [bold]temperatura[/bold] controla isso. Ela reescala os logits antes do sorteio:\n\n"
        "  [bold]T = 0[/bold]  -> sempre o mais provável. Determinístico.\n"
        "  [bold]T = 1[/bold]  -> sorteio com a distribuição natural do modelo.\n"
        "  [bold]T > 1[/bold]  -> distribuição mais plana — candidatos improváveis ganham chance.\n"
        "  [bold]T >> 1[/bold] -> distribuição tão plana que qualquer token pode ganhar. Vira ruído.\n"
    )

    for titulo, prompt, contexto in DEMOS:
        mostrar_demo(titulo, prompt, contexto)

    console.print(
        "[bold]Resumo:[/bold]\n\n"
        "  T = 0   -> sempre o token mais provável. Use para matemática e fatos.\n"
        "  T = 1   -> comportamento padrão. Bom para conversação geral.\n"
        "  T = 1.5 -> mais variedade. Candidatos com menor probabilidade começam a aparecer.\n"
        "  T = 2+  -> ruído. A distribuição fica tão plana que tokens aleatórios ganham.\n\n"
        "  [dim]Temperatura não muda o que o modelo sabe —\n"
        "  só muda de onde dentro do seu conhecimento ele vai sortear.[/dim]\n"
    )

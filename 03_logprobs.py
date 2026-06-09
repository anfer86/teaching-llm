"""
03 - Logprobs: as probabilidades de cada token de saída

Quando o modelo gera texto, internamente ele produz uma distribuição de
probabilidade sobre TODO o vocabulário (~100k tokens).

A API nos deixa ver os TOP-N tokens mais prováveis para cada posição,
junto com seus logprobs (logaritmo natural da probabilidade).

  logprob -> prob  com:  prob = exp(logprob)

  logprob =  0.0   ->  prob = 1.00  (100% -- único candidato)
  logprob = -0.69  ->  prob = 0.50  (50%)
  logprob = -2.30  ->  prob = 0.10  (10%)
  logprob = -6.90  ->  prob = 0.001 (0.1%)

Quanto mais negativo o logprob, menos provável o token.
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
from rich.panel import Panel
from rich import box

load_dotenv()

API_KEY  = os.environ["OPENROUTER_API_KEY"]
MODEL    = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
BASE_URL = "https://openrouter.ai/api/v1"

console = Console()
client  = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# =================================================================
# PROMPTS DE DEMONSTRAÇÃO — modifique para explorar outros exemplos
# Formato: ("Título", "prompt enviado ao modelo")
# =================================================================
DEMOS = [
    (
        "Baixa entropia — resposta quase certa",
        # Fato único e universal — quase 100% no token certo
        "A capital da França é",
    ),
    (
        "Entropia média — resposta única, forma incerta",
        # A resposta matemática é única (e^x), mas o modelo não sabe se vai
        # escrever em texto, LaTeX, "e elevado a x"... a forma varia.
        "A única função que é sua própria derivada é",
    ),
    (
        "Alta entropia — resposta genuinamente disputada",
        # Pelé, Maradona, Messi, Ronaldo... todos têm defensores fervorosos.
        # O modelo foi treinado com textos de humanos que discordam entre si
        # — e isso vai aparecer na distribuição.
        "O melhor jogador da história do futebol é",
    ),
    (
        "Alta entropia — continuação completamente aberta",
        # "Por exemplo," não ancora o tema — qualquer assunto pode vir.
        # Tokens candidatos: 'ao', 'se', 'para', 'quando', 'imagine'...
        "Ensinar matemática exige criatividade. Por exemplo,",
    ),
    (
        "Viés de treino — a mesma pergunta em inglês",
        # A mesma pergunta do exemplo 3, agora em inglês.
        # O corpus de treino em EN tem composição diferente do corpus em PT.
        # A distribuição vai refletir isso — quem lidera muda?
        "The greatest football player in history is",
    ),
]
# =================================================================

TOP_N = 5   # quantos tokens alternativos mostrar por posição
MAX_TOKENS = 6  # quantos tokens de saída analisar


def logprob_to_prob(logprob: float) -> float:
    return math.exp(logprob)


def prob_bar(prob: float, width: int = 20) -> str:
    filled = round(prob * width)
    return "█" * filled + "░" * (width - filled)


def show_logprobs(titulo: str, prompt: str) -> None:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful autocompletion assistant. Predict the next token for the given prompt."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=MAX_TOKENS,
        temperature=0,      # temperatura 0: sempre o token mais provável
        logprobs=True,
        top_logprobs=TOP_N,
    )

    choice = response.choices[0]
    generated_text = choice.message.content
    logprob_content = choice.logprobs.content

    console.rule(titulo)
    console.print(f'[dim]Prompt:[/dim] "{prompt}"')
    console.print(Panel(
        f"[bold]{generated_text}[/bold]",
        title="Texto gerado (temperatura=0)",
        border_style="green",
    ))
    console.print(f"[dim]Para cada posição: top {TOP_N} candidatos e suas probabilidades[/dim]\n")

    for i, token_data in enumerate(logprob_content):
        chosen_token = token_data.token
        chosen_prob  = logprob_to_prob(token_data.logprob)
        top_tokens   = token_data.top_logprobs

        table = Table(
            title=(
                f"Posição {i+1}  |  escolhido: [cyan]{repr(chosen_token)}[/cyan]"
                f"  ({chosen_prob:.1%})"
            ),
            box=box.SIMPLE_HEAVY,
        )
        table.add_column("Token",        style="white",  min_width=14)
        table.add_column("Logprob",      justify="right", style="dim")
        table.add_column("Prob",         justify="right", style="cyan")
        table.add_column("Distribuição", min_width=22)

        for top in sorted(top_tokens, key=lambda x: x.logprob, reverse=True):
            prob = logprob_to_prob(top.logprob)
            chosen = top.token == chosen_token
            table.add_row(
                repr(top.token) + (" <--" if chosen else ""),
                f"{top.logprob:.3f}",
                f"{prob:.2%}",
                f"[green]{prob_bar(prob)}[/green]" if chosen else f"[dim]{prob_bar(prob)}[/dim]",
                style="bold green" if chosen else "",
            )

        console.print(table)


# -----------------------------------------------------------------
# Demo principal
# -----------------------------------------------------------------
if __name__ == "__main__":
    console.rule("[bold]03 — O que o modelo realmente 'pensa' a cada token[/bold]")
    console.print(
        "\nO transformer produz, para cada posição de saída, um número para\n"
        "[bold]cada token do vocabulário[/bold] — uns 100 mil números.\n"
        "Esses números são chamados de [cyan]logits[/cyan], e depois de um softmax viram probabilidades.\n\n"
        "O que a API nos deixa ver são os [bold]logprobs[/bold]: o logaritmo natural dessas probabilidades.\n"
        "A conversão é simples:  [cyan]prob = exp(logprob)[/cyan]\n\n"
        "  logprob =  0.0  ->  prob = 100%  (o modelo está absolutamente certo)\n"
        "  logprob = -0.7  ->  prob =  50%  (cara ou coroa)\n"
        "  logprob = -2.3  ->  prob =  10%  (possível, mas improvável)\n"
        "  logprob = -7.0  ->  prob = 0.1%  (quase impossível)\n\n"
        "Nas tabelas abaixo, cada linha é um token candidato para aquela posição.\n"
        "O que foi efetivamente gerado está marcado com '<--'.\n"
    )

    for i, (titulo, prompt) in enumerate(DEMOS):
        if i == 0:
            console.print(
                "[dim]Vamos começar com algo que o modelo sabe com absoluta certeza.\n"
                "Observe os logprobs próximos de zero — a distribuição vai ser quase um pico único.[/dim]\n"
            )
        elif i == 1:
            console.print(
                "[dim]A resposta matemática é única (e^x), mas o modelo não sabe qual notação usar:\n"
                "texto puro, LaTeX, 'e to the power of x'... Isso já gera mais incerteza.[/dim]\n"
            )
        elif i == 2:
            console.print(
                "[dim]Pelé, Maradona, Messi, Ronaldo — todos têm defensores fervorosos.\n"
                "O modelo foi treinado com textos de humanos que discordam entre si,\n"
                "e essa discordância vai aparecer diretamente na distribuição de tokens.[/dim]\n"
            )
        elif i == 3:
            console.print(
                "[dim]'For example,' é um dos contextos de maior entropia que existe:\n"
                "o modelo sabe que vem um exemplo, mas não tem nenhuma âncora temática\n"
                "para decidir o primeiro token. Observe como a distribuição se espalha.[/dim]\n"
            )
        elif i == 4:
            console.print(
                "[dim]Agora a mesma pergunta do exemplo 3, mas em inglês.\n"
                "O modelo foi treinado com texto dos dois idiomas, mas em proporções\n"
                "muito diferentes. Quem domina a distribuição em inglês?\n"
                "Compare com o resultado em português — o 'viés' do corpus vai aparecer.[/dim]\n"
            )
        show_logprobs(titulo, prompt)

    console.print(
        "\n[bold]O que aprendemos aqui:[/bold]\n\n"
        "  A 'confiança' do modelo varia token a token dentro da mesma resposta.\n"
        "  Ele pode estar 100% certo de que a palavra seguinte é 'Paris',\n"
        "  e ao mesmo tempo indeciso sobre qual pontuação vem depois.\n\n"
        "  A distribuição de tokens não é neutra — ela reflete o corpus de treino.\n"
        "  A mesma pergunta em PT e EN produz distribuições diferentes porque\n"
        "  a proporção de textos sobre cada jogador varia entre os idiomas.\n\n"
        "  Esse 'estado de incerteza' que o modelo tem a cada passo é exatamente\n"
        "  o que a temperatura vai controlar — assunto do próximo script.\n"
    )

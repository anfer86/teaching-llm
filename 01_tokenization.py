"""
01 - Tokenização: de texto para tokens

O que acontece ANTES do texto chegar no modelo:
  texto -> tokenizador -> lista de IDs inteiros -> embedding layer -> modelo

Cada modelo usa um vocabulário fixo de ~100k "pedaços de palavra" (tokens).
O tokenizador (BPE - Byte Pair Encoding) aprende quais sequências de caracteres
são mais comuns e vira cada uma num token único.

Dependências: tiktoken  (o tokenizador do GPT, sem chamar a API)
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import tiktoken
from rich.console import Console
from rich.table import Table
from rich import print as rprint

console = Console()

# -----------------------------------------------------------------
# Paleta de cores para visualizar tokens no texto original
# -----------------------------------------------------------------
COLORS = ["bold cyan", "bold magenta", "bold yellow", "bold green", "bold blue", "bold red"]


def colorize_tokens(text: str, encoding: tiktoken.Encoding) -> None:
    """Imprime o texto original com cada token em uma cor diferente."""
    token_ids = encoding.encode(text)
    console.print("\n[bold]Texto com tokens coloridos:[/bold]")
    colored = ""
    for i, token_id in enumerate(token_ids):
        token_bytes = encoding.decode_single_token_bytes(token_id)
        token_str = token_bytes.decode("utf-8", errors="replace")
        color = COLORS[i % len(COLORS)]
        colored += f"[{color}]{token_str}[/{color}]"
    console.print(colored)


def show_token_table(text: str, encoding: tiktoken.Encoding) -> None:
    """Tabela com: posição | token ID | texto do token | bytes."""
    token_ids = encoding.encode(text)

    table = Table(title=f"Tokens — vocabulário: {encoding.name}", show_lines=True)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Token ID", justify="right", style="cyan")
    table.add_column("Texto", style="white")
    table.add_column("Bytes (hex)", style="dim")

    for i, token_id in enumerate(token_ids):
        token_bytes = encoding.decode_single_token_bytes(token_id)
        token_str = token_bytes.decode("utf-8", errors="replace")
        hex_repr = token_bytes.hex()
        table.add_row(str(i), str(token_id), repr(token_str), hex_repr)

    console.print(table)
    console.print(
        f"\n[bold]Resumo:[/bold] {len(text)} caracteres  ->  "
        f"[cyan]{len(token_ids)} tokens[/cyan]  "
        f"(~{len(text)/len(token_ids):.1f} chars/token)"
    )


def compare_texts(pairs: list[tuple[str, str]], encoding_name: str = "cl100k_base") -> None:
    """
    Compara eficiência de tokenização entre pares de textos com mesmo conteúdo.
    pairs: lista de (rótulo, texto)
    """
    enc = tiktoken.get_encoding(encoding_name)

    table = Table(title="Eficiência de tokenização — mesmo conteúdo em idiomas diferentes",
                  show_lines=True)
    table.add_column("Idioma / conteúdo", style="white",  min_width=22)
    table.add_column("Chars",             justify="right")
    table.add_column("Tokens",            justify="right", style="cyan")
    table.add_column("Chars/token",       justify="right", style="green")
    table.add_column("Overhead vs EN",    justify="right", style="yellow")

    # calcula a baseline de cada grupo (primeiro item do par EN/PT)
    results = []
    for label, text in pairs:
        n_tokens = len(enc.encode(text))
        ratio = len(text) / n_tokens if n_tokens else 0
        results.append((label, len(text), n_tokens, ratio))

    # baseline: primeira entrada de cada grupo de 2
    for i, (label, n_chars, n_tokens, ratio) in enumerate(results):
        baseline_tokens = results[i - (i % 2)][2]   # tokens do EN do mesmo par
        if i % 2 == 0:
            overhead = ""
        else:
            pct = (n_tokens - baseline_tokens) / baseline_tokens * 100
            overhead = f"+{pct:.0f}% tokens" if pct > 0 else f"{pct:.0f}%"

        table.add_row(label, str(n_chars), str(n_tokens), f"{ratio:.2f}", overhead)

    console.print(table)


# =================================================================
# EXEMPLOS — modifique aqui para explorar textos diferentes
# Formato: ("Título", "texto a tokenizar", "explicação para a audiência")
# =================================================================
EXEMPLOS = [
    (
        "Frase em português",
        "Olá, como você está hoje?",
        "Repare que 'Olá' vira DOIS tokens: 'Ol' e 'á' separados.\n"
        "O acento não tem um token próprio frequente neste vocabulário —\n"
        "o tokenizador simplesmente não viu essa combinação com frequência suficiente\n"
        "para merecer uma entrada única. Já ' você' e ' está' cabem num token só.",
    ),
    (
        "Frase em inglês",
        "Hello, how are you doing today?",
        "Compare com a frase anterior em português: praticamente todas as palavras\n"
        "em inglês têm token próprio. O vocabulário foi construído a partir de um\n"
        "corpus dominado por texto em inglês — e isso tem consequências práticas\n"
        "de custo e velocidade para quem usa o modelo em outros idiomas.",
    ),
    (
        "Expressão matemática",
        "The derivative of f(x) = x^2 is f'(x) = 2x.",
        "Matematica mistura tokens de texto ('derivative', 'of') com símbolos\n"
        "individuais ('(', ')', '=', '^'). Note que 'f' sozinho vira um token,\n"
        "mas 'f(' já pode ser tratado diferente. Isso explica por que LLMs às\n"
        "vezes 'escorregam' em contas: eles veem os números como tokens textuais,\n"
        "não como valores numéricos.",
    ),
    (
        "Código Python",
        "def hello(name):\n    print(f'Hello, {name}!')",
        "Python é tokenizado de forma muito eficiente — palavras-chave como 'def'\n"
        "e ' print' têm tokens dedicados. Até o recuo de 4 espaços vira um único\n"
        "token ('   '). Isso reflete a enorme quantidade de código Python que\n"
        "existia na internet quando o vocabulário foi construído.",
    ),
    (
        "Números — uma surpresa",
        "1234 vs 1 2 3 4 vs 1,234",
        "Aqui está uma das maiores 'armadilhas' de tokenização: '1234' não é um\n"
        "token único — é '123' + '4'. E o mesmo número separado por espaços vira\n"
        "tokens completamente diferentes. O modelo processa aritmética olhando\n"
        "para pedaços de texto, não para valores — por isso multiplicar 7 x 8\n"
        "pode dar certo, mas 347 x 892 frequentemente falha.",
    ),
]

# Pares EN/PT com o mesmo conteúdo — usados na comparação final
# Formato: pares consecutivos (EN, PT) sobre o mesmo assunto
COMPARACAO = [
    # --- cotidiano ---
    (
        "EN — cotidiano",
        "The weather has been quite pleasant this week. I went for a walk in the park "
        "and enjoyed the warm sunshine. The trees are blooming and the birds are singing.",
    ),
    (
        "PT — cotidiano",
        "O tempo tem sido bastante agradável esta semana. Fui caminhar no parque e "
        "aproveitei o sol quente. As árvores estão florindo e os pássaros estão cantando.",
    ),
    # --- matemática ---
    (
        "EN — matemática",
        "The derivative of a function measures the rate at which the function changes. "
        "For example, the derivative of f of x equals x squared is f prime of x equals "
        "two x, which means the slope of the curve increases linearly.",
    ),
    (
        "PT — matemática",
        "A derivada de uma função mede a taxa na qual a função muda. "
        "Por exemplo, a derivada de f de x igual a x ao quadrado é f linha de x igual "
        "a dois x, o que significa que a inclinação da curva cresce linearmente.",
    ),
    # --- inteligência artificial ---
    (
        "EN — inteligência artificial",
        "Large language models are trained on vast amounts of text data using a "
        "self-supervised learning objective. They learn to predict the next token in a "
        "sequence, which forces the model to develop internal representations of grammar, "
        "facts, and reasoning patterns.",
    ),
    (
        "PT — inteligência artificial",
        "Grandes modelos de linguagem são treinados em enormes quantidades de dados de "
        "texto usando um objetivo de aprendizado auto-supervisionado. Eles aprendem a "
        "prever o próximo token em uma sequência, o que força o modelo a desenvolver "
        "representações internas de gramática, fatos e padrões de raciocínio.",
    ),
]
# =================================================================


# -----------------------------------------------------------------
# Demo principal
# -----------------------------------------------------------------
if __name__ == "__main__":
    # cl100k_base = vocabulário usado pelo GPT-3.5 e GPT-4
    enc = tiktoken.get_encoding("cl100k_base")

    console.rule("[bold]01 — Tokenização[/bold]")
    console.print(
        "\nAntes de qualquer coisa: um modelo de linguagem nunca lê texto.\n"
        "Ele recebe uma [bold]lista de números inteiros[/bold] — e devolve outra lista de números inteiros.\n\n"
        "Quem faz a tradução texto <-> números é o [bold]tokenizador[/bold].\n"
        "Ele usa um vocabulário fixo de ~100 mil 'pedaços de palavra' chamados [cyan]tokens[/cyan].\n\n"
        "Como esse vocabulário é construído? Por frequência: o algoritmo BPE (Byte Pair Encoding)\n"
        "olha para bilhões de textos e agrupa as sequências de caracteres que aparecem juntas\n"
        "com mais frequência. 'ing', 'tion', 'def ', 'print' — todos viraram tokens únicos\n"
        "porque aparecem em milhões de documentos.\n"
    )

    for i, (titulo, texto, explicacao) in enumerate(EXEMPLOS, start=1):
        console.rule(f"Exemplo {i} — {titulo}")
        console.print(f"\n[dim]{explicacao}[/dim]\n")
        colorize_tokens(texto, enc)
        show_token_table(texto, enc)

    console.rule("Comparação: mesmo conteúdo em inglês e português")
    console.print(
        "\nAgora vamos medir o impacto do idioma de forma direta:\n"
        "o mesmo texto, traduzido — e contamos quantos tokens cada versão usa.\n\n"
        "Lembre que tokens = custo de API + velocidade de processamento.\n"
        "Usar um LLM em português é literalmente mais caro do que em inglês\n"
        "para transmitir a mesma quantidade de informação.\n"
    )
    compare_texts(COMPARACAO, encoding_name="cl100k_base")
    console.print(
        "\n[dim]A coluna 'Overhead vs EN' mostra o custo extra do português.\n"
        "Não é um problema do português — é uma consequência direta de onde\n"
        "estava a maior parte do texto quando o vocabulário foi construído.[/dim]\n"
    )

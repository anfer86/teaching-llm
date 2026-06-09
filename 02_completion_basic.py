"""
02 - Completion básica: input → LLM → output

O que acontece aqui:
  1. Você manda uma lista de mensagens (cada uma com role + content)
  2. O modelo processa via transformer (atenção entre tokens)
  3. Devolve novos tokens, um a um (streaming), até um token especial de fim

Também mostramos a diferença entre HTTP puro e o SDK da OpenAI —
ambos fazem exatamente a mesma coisa, o SDK só embrulha o HTTP.
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os
import json
import requests
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

load_dotenv()

API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL   = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
BASE_URL = "https://openrouter.ai/api/v1"

console = Console()


# -----------------------------------------------------------------
# Versão 1: HTTP puro com requests  (didática: vê o JSON real)
# -----------------------------------------------------------------
def completion_via_http(messages: list[dict], temperature: float = 0.7) -> str:
    """Chama a API via HTTP bruto — você vê exatamente o que sai e o que chega."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
    }

    console.print("\n[bold dim]── HTTP Request ──[/bold dim]")
    console.print(Panel(
        Syntax(json.dumps(payload, indent=2, ensure_ascii=False), "json", theme="monokai"),
        title="POST /chat/completions  (corpo da requisição)",
        border_style="dim",
    ))

    response = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
    )
    response.raise_for_status()
    data = response.json()

    console.print(Panel(
        Syntax(json.dumps(data, indent=2, ensure_ascii=False), "json", theme="monokai"),
        title="HTTP Response  (corpo da resposta)",
        border_style="dim",
    ))

    return data["choices"][0]["message"]["content"]


# -----------------------------------------------------------------
# Versão 2: SDK da OpenAI  (o que se usa na vida real)
# -----------------------------------------------------------------
def completion_via_sdk(messages: list[dict], temperature: float = 0.7) -> str:
    """Mesma chamada, mas via SDK — muito mais legível."""
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content


# -----------------------------------------------------------------
# Versão 3: Streaming  (você vê os tokens chegando um a um)
# -----------------------------------------------------------------
def completion_streaming(messages: list[dict], temperature: float = 0.7) -> str:
    """
    Streaming = o modelo manda cada token assim que gera.
    Veja como o texto aparece progressivamente — exatamente como no ChatGPT.
    """
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        stream=True,
    )

    full_response = ""
    console.print("\n[bold]Tokens chegando (streaming):[/bold] ", end="")
    for chunk in stream:
        token = chunk.choices[0].delta.content or ""
        console.print(token, end="", highlight=False)
        full_response += token
    console.print()  # nova linha
    return full_response


# -----------------------------------------------------------------
# Demo principal
# -----------------------------------------------------------------
if __name__ == "__main__":
    console.rule("[bold]02 — Do texto ao modelo: a chamada de API[/bold]")
    console.print(
        "\nNo script anterior vimos que o modelo recebe tokens, não texto.\n"
        "Agora vamos ver o que acontece na prática quando fazemos uma pergunta:\n\n"
        "  1. Você envia uma lista de [bold]mensagens[/bold] (cada uma com um papel: system, user, assistant)\n"
        "  2. O modelo processa tudo via transformer — veremos isso em detalhe no próximo script\n"
        "  3. Ele devolve novos tokens, um a um, até decidir parar\n\n"
        "Toda essa comunicação acontece via [bold]HTTP[/bold] — uma chamada POST comum.\n"
        "Vamos abrir o capô e ver o JSON real antes de usar o SDK.\n"
    )

    messages = [
        {
            "role": "system",
            "content": "Você é um assistente didático. Responda em no máximo 2 frases.",
        },
        {
            "role": "user",
            "content": "O que é um transformer em IA?",
        },
    ]

    # --- 1. HTTP puro ---
    console.rule("Versão 1 — HTTP puro: o que realmente sai do seu computador")
    console.print(
        "\nAntes do SDK, antes de qualquer abstração: o que a API recebe é\n"
        "exatamente este JSON abaixo. O campo [cyan]messages[/cyan] é a 'memória' do modelo\n"
        "para essa conversa — ele não tem estado entre chamadas, tudo precisa estar aqui.\n"
    )
    result_http = completion_via_http(messages)
    console.print(Panel(result_http, title="Resposta extraída do JSON", border_style="cyan"))
    console.print(
        "\n[dim]Repare no campo 'usage' da resposta: ele conta tokens de entrada (prompt_tokens)\n"
        "e de saída (completion_tokens). É assim que as APIs cobram — por token processado.[/dim]\n"
    )

    # --- 2. SDK ---
    console.rule("Versão 2 — SDK da OpenAI: mesma chamada, código mais limpo")
    console.print(
        "\nO SDK é só uma camada de conveniência em cima desse mesmo HTTP.\n"
        "Ele cuida de serializar o JSON, montar os headers e deserializar a resposta.\n"
        "Na prática é o que todo mundo usa:\n"
    )
    sdk_code = '''\
client = OpenAI(api_key=API_KEY, base_url="https://openrouter.ai/api/v1")
response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=messages,
    temperature=0.7,
)
print(response.choices[0].message.content)'''
    console.print(Syntax(sdk_code, "python", theme="monokai"))
    result_sdk = completion_via_sdk(messages)
    console.print(Panel(result_sdk, title="Resposta (SDK)", border_style="green"))

    # --- 3. Streaming ---
    console.rule("Versão 3 — Streaming: os tokens chegando um a um")
    console.print(
        "\nEsta é a parte mais reveladora: o modelo não 'pensa' e depois responde.\n"
        "Ele gera [bold]um token por vez[/bold], e cada token gerado é enviado imediatamente.\n\n"
        "É exatamente isso que você vê no ChatGPT quando o texto vai aparecendo aos poucos.\n"
        "Observe o texto chegando em tempo real:\n"
    )
    completion_streaming(messages)
    console.print(
        "\n[bold]Conceito-chave — geração autorregressiva:[/bold]\n"
        "Cada token gerado passa a fazer parte do contexto para o próximo.\n"
        "O modelo nunca 'volta atrás' — se gerou um token errado, ele tenta\n"
        "se recuperar nos tokens seguintes. Não há revisão, só avanço.\n"
    )

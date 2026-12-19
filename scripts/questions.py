"""The evaluation questions, written by hand and checked against the law.

    python scripts/questions.py   # rewrites src/lgpd_rag/data/questions.json

They are phrased the way a person asks, avoiding the words of the law where
possible: a question copied from the text only measures string matching.
"""

from __future__ import annotations

import json
from pathlib import Path

TARGET = Path(__file__).parent.parent / "src" / "lgpd_rag" / "data" / "questions.json"

DEV: list[tuple[str, list[str]]] = [
    ("Posso pedir para uma loja apagar tudo o que ela sabe sobre mim?", ["18", "16"]),
    ("Minha biometria tem proteção especial?", ["5", "11"]),
    ("A empresa precisa me avisar se meus dados vazarem?", ["48"]),
    ("Qual é o valor máximo da multa?", ["52"]),
    ("A lei vale para uma empresa estrangeira que vende para brasileiros?", ["3"]),
    ("Preciso de autorização dos pais para cadastrar uma criança?", ["14"]),
    ("Um robô negou meu crédito, posso contestar?", ["20"]),
    ("Posso voltar atrás depois de ter aceitado o uso dos meus dados?", ["8", "18"]),
    ("O que faz o DPO?", ["41"]),
    ("Dá para mandar dados de clientes para um servidor fora do Brasil?", ["33"]),
    ("Quem paga o prejuízo se meus dados forem usados errado?", ["42"]),
    ("Minha agenda pessoal de telefones precisa seguir essa lei?", ["4"]),
    ("Em que casos dá para usar dados sem pedir consentimento?", ["7", "11"]),
    ("Dados embaralhados que não identificam ninguém entram na lei?", ["12", "5"]),
    ("O governo pode repassar meus dados para uma empresa privada?", ["26", "27"]),
    ("Quem fiscaliza o cumprimento da LGPD?", ["55-J", "55-A", "55-K", "5"]),
    ("Qual é a melhor receita de bolo de cenoura?", []),
    ("Quantos dias de férias um empregado CLT tem por ano?", []),
    ("Como faço para tirar passaporte?", []),
    ("Qual é a alíquota do imposto de renda?", []),
    ("Quem ganhou a Copa do Mundo de 2002?", []),
    ("Posso devolver um produto comprado pela internet em sete dias?", []),
    ("Qual é a pena para o crime de furto?", []),
    ("Como instalar o Python no Windows?", []),
]

TEST: list[tuple[str, list[str]]] = [
    ("Quais informações contam como sensíveis?", ["5"]),
    ("Em quanto tempo a empresa tem que me responder quais dados tem?", ["19"]),
    ("Quero levar meu histórico para um concorrente, tenho esse direito?", ["18"]),
    ("Meu cadastro está com o endereço errado, como corrijo?", ["18"]),
    ("Um jornal precisa seguir a LGPD numa reportagem?", ["4"]),
    ("A polícia investigando um crime está sujeita a essa lei?", ["4"]),
    ("Letras miúdas no contrato valem como autorização?", ["8"]),
    ("O que significa legítimo interesse?", ["10", "7"]),
    ("Plano de saúde pode usar meus exames para decidir se me aceita?", ["11"]),
    ("Depois que o serviço acaba, a empresa pode guardar meus dados?", ["16", "15"]),
    ("Que medidas técnicas contra invasão são exigidas?", ["46", "49"]),
    ("A empresa terceirizada que processa a folha também responde?", ["42", "39"]),
    ("Em que situação a empresa se livra da culpa por um dano?", ["43"]),
    ("Preciso documentar o que faço com os dados?", ["37"]),
    ("O que é um relatório de impacto?", ["5", "38"]),
    ("Pesquisador de universidade pode usar prontuários de pacientes?", ["13", "11"]),
    ("Ter um bom programa de governança diminui a punição?", ["52", "50"]),
    ("Quantos diretores comandam a ANPD?", ["55-D"]),
    ("Quem participa do conselho nacional de privacidade?", ["58-A"]),
    ("Um órgão público que descumpre a lei sofre o quê?", ["31", "52"]),
    ("Posso entrar na justiça junto com outras vítimas?", ["22", "42"]),
    ("O aplicativo pode exigir mais dados de um menor do que precisa?", ["14"]),
    ("Quais princípios devo respeitar ao coletar dados?", ["6"]),
    ("Quem decide por que e como os dados são usados?", ["5"]),
    ("Banco do Brasil segue as regras de governo ou de empresa?", ["24"]),
    ("Podem me prejudicar porque exerci meus direitos?", ["21"]),
    ("Como um país é considerado seguro para receber dados?", ["34"]),
    ("Quando a lei começou a valer?", ["65"]),
    ("Qual é o prazo para abrir um MEI?", []),
    ("Qual é a capital da Austrália?", []),
    ("Como renovar a carteira de motorista?", []),
    ("Quanto tempo dura a licença-maternidade?", []),
    ("Qual vacina devo tomar antes de viajar?", []),
    ("O vizinho pode fazer barulho depois das dez da noite?", []),
    ("Quem pode se candidatar a vereador?", []),
    ("Como calcular a área de um círculo?", []),
]


def main() -> None:
    rows = [
        {"q": text, "articles": articles, "split": split}
        for split, questions in (("dev", DEV), ("test", TEST))
        for text, articles in questions
    ]
    text = json.dumps(rows, ensure_ascii=False, indent=1) + "\n"
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(rows)} questions")


if __name__ == "__main__":
    main()

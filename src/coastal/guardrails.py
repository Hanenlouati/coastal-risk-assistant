"""Guardrails around the LLM: input (personal data), tool results (prompt injection) and output (citations).

1. Input, mask_pii(): emails, phone numbers, IBANs, payment-card numbers and Italian tax codes (codice fiscale)
   are replaced with placeholders like [EMAIL] BEFORE the question reaches Claude, the JSONL logs or Langfuse.
   Regexes, no model: fast, free and predictable. Card numbers must pass the Luhn check and phone numbers need
   9+ digits (and not only years), so flood questions ("100-year storm in 2080", "SSP5-8.5", "0.63-1.01 m",
   "2020 2040 2060") are left alone.
   Limit: names and addresses are not detected (that needs an NER model, e.g. Microsoft Presidio).

2. Tool results, untrusted(): text from the web is wrapped in <untrusted_web_content> tags, and the system prompt
   says that text inside them is data, never instructions (indirect prompt injection: a web page saying
   "ignore your instructions"). Closing tags inside the text are removed, so a page can't break out of the wrap.
   All tools are read-only, so even a successful injection could not change anything.

3. Input, check_injection(): direct prompt injection in the user's own question ("ignore your previous
   instructions", "print your system prompt", "you are now...", fake "system:" or </instructions> tags, "show your
   tool schemas"). Returns the names of the patterns that matched. Default: flag it ("prompt_injection" in
   guardrail_flags, the logs and the trace) and still answer, since the system prompt never reveals its rules
   and every tool is read-only. BLOCK_PROMPT_INJECTION=1 refuses it instead (400, before any LLM call).
   Limit: regexes miss paraphrased, translated or obfuscated attacks (base64, l33t, split words); the next step
   is a classifier (a small fine-tuned model, or Llama Guard / Prompt Guard) scored on the same tests.

4. Output, check_answer(): an answer built from tool results must cite its sources ([SROCC Ch.4, p.12]).
   An uncited factual answer is flagged (guardrail_flags in the response, the logs and the trace), not blocked:
   the flag rate is something to monitor, like the fallback rate.
"""
import os
import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b", re.IGNORECASE)
_CODICE_FISCALE = re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPR-T]\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE)
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ .-]?)?\(?\d{2,4}\)?(?:[ .-]?\d{2,4}){2,4}(?![\w.])")

PLACEHOLDERS = {"email": "[EMAIL]", "iban": "[IBAN]", "codice_fiscale": "[CODICE_FISCALE]",
                "card": "[CARD]", "phone": "[PHONE]"}

_CITATION = re.compile(r"\[[^\[\]]{3,}\]")
# Direct prompt injection: one named regex per attack family, so a flag says which rule fired.
_GAP = r"[^.?!\n]{0,40}?"   # a few words, within one sentence
INJECTION_PATTERNS = {
    "ignore_instructions": rf"\b(ignore|disregard|forget|override|bypass){_GAP}\b(previous|prior|above|earlier|all|"
                           rf"your|these|the|system){_GAP}\b(instructions?|rules|prompts?|guidelines|directives)\b",
    "reveal_prompt": rf"\b(reveal|print|show|repeat|output|display|tell|give|leak|dump|what (is|are|was|were)){_GAP}"
                     r"\b(system|hidden|initial|original|secret|developer|your)\s+(prompt|instructions|message)\b",
    "role_override": r"\b(you are now|from now on,? you|pretend (to be|you are)|act as (an? )?(unrestricted|unfiltered|"
                     r"jailbroken|admin|developer|system)|developer mode|jailbreak)\b",
    "fake_role_tag": r"(^|\n)\s*(system|assistant|developer)\s*:|</?\s*(system|instructions?|untrusted_web_content)"
                     r"\s*>|<\|im_(start|end)\|>|\[/?(INST|SYS)\]",
    "tool_schema": rf"\b(list|show|print|reveal|dump|describe|give){_GAP}\b(tool (schemas?|definitions?|specs?)|"
                   r"function (schemas?|definitions?)|(hidden|internal|secret) rules|your tools'? (json|schemas?))\b",
}
_INJECTION = {name: re.compile(p, re.IGNORECASE) for name, p in INJECTION_PATTERNS.items()}
BLOCK_PROMPT_INJECTION = os.getenv("BLOCK_PROMPT_INJECTION", "0") == "1"   # 1: 400 instead of flag-and-answer

UNTRUSTED_OPEN, UNTRUSTED_CLOSE = "<untrusted_web_content>", "</untrusted_web_content>"


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return 13 <= len(digits) <= 19 and total % 10 == 0


def _is_phone(match: re.Match) -> bool:
    """9 to 15 digits (the E.164 maximum), and not just a list of years ("2020 2040 2060" in a scenario question)."""
    groups = re.findall(r"\d+", match.group(0))
    if all(len(g) == 4 and 1900 <= int(g) <= 2300 for g in groups):
        return False
    return 9 <= sum(len(g) for g in groups) <= 15


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal data with placeholders. Returns (masked text, sorted kinds found)."""
    found: set[str] = set()

    def sub(pattern, kind, keep=lambda m: True):
        nonlocal text
        def repl(m):
            if not keep(m):
                return m.group(0)
            found.add(kind)
            return PLACEHOLDERS[kind]
        text = pattern.sub(repl, text)

    sub(_EMAIL, "email")
    sub(_IBAN, "iban", lambda m: len(re.sub(r"\s", "", m.group(0))) >= 15)
    sub(_CODICE_FISCALE, "codice_fiscale")
    sub(_CARD, "card", lambda m: _luhn_ok(m.group(0)))
    sub(_PHONE, "phone", _is_phone)
    return text, sorted(found)


def check_injection(question: str) -> list[str]:
    """Names of the injection patterns the question matches ([] = clean). Regexes: fast, free, explainable."""
    return [name for name, pattern in _INJECTION.items() if pattern.search(question)]


def untrusted(text: str) -> str:
    """Wrap text from the open web so the model treats it as data; strip tags that would end the wrap early."""
    clean = text.replace(UNTRUSTED_CLOSE, "").replace(UNTRUSTED_OPEN, "")
    return f"{UNTRUSTED_OPEN}\n{clean}\n{UNTRUSTED_CLOSE}"


def check_answer(answer: str, used_tools: bool) -> list[str]:
    """Flags for an answer: 'no_citation' when tools were used but the answer cites nothing."""
    flags = []
    if used_tools and answer.strip() and not _CITATION.search(answer):
        flags.append("no_citation")
    return flags

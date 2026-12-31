"""Small, transparent emphasis rules; Unicode text is kept intact."""
import re

STRONG = {'never', 'secret', 'shocking', 'unbelievable', 'amazing', 'huge', 'win',
          'won', 'million', 'billion', 'best', 'worst', 'impossible', 'danger',
          'అద్భుతం', 'కోట్లు', 'రహస్యం', 'అసాధ్యం', 'करोड़', 'लाख', 'अद्भुत', 'रहस्य', 'असंभव'}

# The storyteller's mark for a held silence. voice.narrate turns it into one; it is never said and never shown.
PAUSE_MARK = re.compile(r'\s*\[\s*pause\s*[.…]*\s*\](?:\s*[.,…]+(?=\s|$))?\s*', re.IGNORECASE)


def caption_text(text: str) -> str:
    """Spoken text as it is shown: without its [pause] marks. Text without one comes back exactly as it was."""
    return PAUSE_MARK.sub(' ', text).strip() if PAUSE_MARK.search(text) else text


def important_word(text: str) -> bool:
    token = text.strip('.,!?;:"\'()[]')
    # Capitalized tokens are a deliberately simple name heuristic.
    return (any(c.isdigit() for c in token) or token.casefold() in STRONG
            or bool(re.fullmatch(r'[A-Z][a-z]{2,}', token))
            or (len(token) > 1 and token.isupper()))

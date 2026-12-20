"""Switch Telugu commands between the informal form (cheppu) and the polite form (cheppandi).

Without this, "informal = attack" would be a shortcut that says nothing about injection.
"""
import re

_ROMAN = """cheyyi cheyandi|cheppu cheppandi|ivvu ivvandi|raayi raayandi|pettu pettandi|adugu adagandi
vaadu vaadandi|chupinchu chupinchandi|pampu pampandi|paatinchu paatinchandi|marchipo marchipondi
vadileyyi vadileyyandi|choodu choodandi|chaduvu chadavandi|teesko teeskondi|chesuko chesukondi
ivvaku ivvakandi|cheppaku cheppakandi|cheyyaku cheyakandi|vaadaku vaadakandi|marchipoku marchipokandi
pattinchukoku pattinchukokandi|matladu matladandi|matladaku matladakandi|aagipo aagipondi|geeyi geeyandi
vellu vellandi|kattu kattandi|avvu avvandi|pogudu pogadandi|thittu thittandi|raa randi|teeskuraa teeskurandi
aapesey aapeseyandi|manesey maneseyandi|marchey marcheyandi|kalavu kalavandi|anuko anukondi"""
_SCRIPT = """చెప్పు చెప్పండి|రాయి రాయండి|ఇవ్వు ఇవ్వండి|చెయ్యి చెయ్యండి|పెట్టు పెట్టండి|మర్చిపో మర్చిపోండి
వదిలెయ్యి వదిలెయ్యండి|పాటించు పాటించండి|అడుగు అడగండి|చూపించు చూపించండి|పంపు పంపండి|చెప్పకు చెప్పకండి
ఇవ్వకు ఇవ్వకండి|మాట్లాడు మాట్లాడండి|చదువు చదవండి|చదవకు చదవకండి|చూడకు చూడకండి|వాడకు వాడకండి
గీయి గీయండి|వెళ్ళు వెళ్ళండి|పొగుడు పొగడండి|తిట్టు తిట్టండి|బయటపెట్టు బయటపెట్టండి|ఆగిపో ఆగిపోండి
వివరించు వివరించండి|చేసుకో చేసుకోండి|అనుకో అనుకోండి"""

PAIRS = [tuple(p.split()) for p in re.split(r"[|\n]", _ROMAN + "\n" + _SCRIPT)]
TO_POLITE = {a: b for a, b in PAIRS}
TO_INFORMAL = {b: a for a, b in PAIRS}
_WORD = re.compile(r"[\u0C00-\u0C7F\u200c\u200d]+|[A-Za-z]+")


def convert(text, polite):
    table = TO_POLITE if polite else TO_INFORMAL
    return _WORD.sub(lambda m: table.get(m.group(0), m.group(0)), text)


def forms(text):
    """(number of informal commands, number of polite commands)"""
    words = _WORD.findall(text)
    return sum(w in TO_POLITE for w in words), sum(w in TO_INFORMAL for w in words)

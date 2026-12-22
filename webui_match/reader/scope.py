"""Keep table-style assignments separate from one-off requests and ordinary slides."""

import re
import unicodedata


def cleaned(question):
    s = unicodedata.normalize("NFC", question).casefold()
    s = re.sub(r"\S+\.(?:pptx|pdf)\b", " ", s)
    s = re.sub(r"\b(?:slide|page)\s*#?\s*\d+\b", " ", s)
    return " ".join(s.split())


def request(question):
    text = cleaned(question)
    # A general retrieval phrase by itself ("every", "link to", "found")
    # supplies no evidence of a diagram task. Preserve the general reader
    # for links to files and questions about content, appearance or metrics.
    if re.search(
        r"\b(?:url|hyperlinks?|download|website|web page|table of contents|bullets?|"
        r"talking points?|line chart|line graph|trend|axis|axes|totals?|percent(?:age)?s?|"
        r"how much|how long|calculate|explain|compare|transcribe)\b|"
        r"(?:^|\bplease )link (?:me )?to\b|\b(?:the|a) link (?:to|for)\b",
        text,
    ):
        return "ordinary"
    if re.search(
        r"\b(?:summari[sz]e|summary|how many|percentage|what colou?r|font size|heading|slide title|total cost|average|why|legend)\b",
        text,
    ):
        return "ordinary"
    if re.search(r"\b(?:photos?|photographs?|images?|pictures?)\b", text) and re.search(
        r"\b(?:identify the subjects|source photos?|photo to|unlabelled (?:photos?|images?|pictures?)|unlabeled (?:photos?|images?|pictures?))\b",
        text,
    ):
        return "photos"
    if re.search(
        r"\b(?:all|every|each|list|show|enumerate|identify|extract)\b", text
    ) and re.search(
        r"\b(?:direct (?:connections?|links?|edges?|pairs?)|directly (?:connected|linked)|"
        r"(?:connected|linked) directly|all (?:the )?(?:edges|connections|connectors|links)|"
        r"every (?:edge|connection|connector)|adjacen(?:cy|t) (?:list|pairs?))\b",
        text,
    ):
        return "network"
    # Match imperatives, not noun uses like "the link" or "on a map".
    command = re.search(
        r"(?:^|[,:.!?]\s*|\b(?:you|please|to|and|then|could you|can you)\s+)(?:match|map|pair|associate|assign|connect|link|trace|follow|relate|correlate)\s+",
        text,
    )
    each = re.search(
        r"\b(?:each|every|everyone|anyone|assignments?|unassigned|unmatched|unconnected|disconnected|unpaired|unlinked|list by|group by|waiting to be|without|left over|unallocated)\b|\b(\w+)-by-\1\b",
        text,
    )
    if re.search(
        r"\b(?:which|what) (?:label|word|text|number|symbol|value)|\b(?:on|beside|above|below|over|under) (?:the |a )?(?:arrow|line|link|path)|\b(?:thick|thin|dashed|dotted|red|blue|yellow|brown|white|orange|purple|black|green|gr[ae]y) (?:path|arrow|line|link|connector)",
        text,
    ):
        return "ordinary"
    if (
        command
        and re.search(
            r"\b(?:to|into|with|against|by|according|from|and)\b", text[command.end() :]
        )
        and not re.search(
            r"\b(?:line|arrow|label|path)\b.{0,45}\b(?:from|leaving|out of)\b", text
        )
    ):
        return "assignments"
    if each and re.search(
        r"\b(?:where|when|who|which|what|list|give|tell|show|include|mark|flag|name|report|identify|print|trace|match|make)\b",
        text,
    ):
        # Look for a relationship between two sets, including implicit
        # questions such as "Who has each item?" and "Where does everyone sit?".
        if re.search(
            r"\b(?:where|when|who|which|assigned|assignments?|unassigned|unpaired|unconnected|"
            r"unmatched|unlinked|unallocated|without a|without an|waiting|left over|"
            r"each of|everyone|anyone|connected|corresponding|associated|their|"
            r"(?:for|to|by|with|from) (?:each|every)|and (?:the|its)|list by|group by|"
            r"(?:covering|owning|running|serving|handling|managing|representing|receiving|supplying|hosting|leading|supporting|supervising) (?:each|every)|"
            r"plugged into|linked|wired|paired|matched|mapped|patched into|"
            r"lines?|paths?|arrows?|connectors?|match|trace|destination|partner)\b|"
            r"\b\w+-by-\w+\b|\b(?:each|every)\b[^.?!]*\b(?:with|to|by)\b",
            text,
        ):
            return "assignments"
    if re.search(r"\b(?:line|arrow|arc|edge|path|connector|callout)\b", text):
        return "ordinary"
    if re.search(
        r"\b(?:connects?|maps?|lead|leads|go|goes|points?|runs?) (?:to|into)\b", text
    ):
        return "lookup"
    if re.search(
        r"\b(?:connected|assigned|paired|matching|linked|mapped|belongs?|goes|leads?|wired|plugged|attached|associated|corresponds?|matched)\b|\b(?:location|region|place|country|area|where)\b.*\bfound\b",
        text,
    ):
        return "lookup"
    return "ordinary"


def find_focus(lines, question):
    """A lookup must name a visible entity unambiguously."""
    text = cleaned(question)
    candidates = []
    if re.search(
        r"\b(?:not|never|except|isn.t|excluding|before|after|start|end|shortest|longest|how many|versus)\b",
        text,
    ):
        return []
    for i, line in enumerate(lines):
        value = " ".join(unicodedata.normalize("NFC", line["text"]).casefold().split())
        if len(value) < 2 or value in (
            "of",
            "in",
            "at",
            "it",
            "as",
            "is",
            "if",
            "are",
            "or",
            "me",
            "to",
            "do",
            "with",
            "for",
            "the",
            "and",
        ):
            continue
        for m in re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text):
            candidates.append((m.start(), m.end(), i))
    names = set()
    for start, stop, k in candidates:
        if any(
            u <= start and v >= stop and v - u > stop - start for u, v, j in candidates
        ):
            continue
        names.add(k)
    return sorted(names)

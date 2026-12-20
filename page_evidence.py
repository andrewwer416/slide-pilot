"""Page-local evidence for the standalone Pipe. No host paths or model calls."""

import re
import threading
import unicodedata


def _literal_label(value):
    # Do not collapse punctuation in identifiers (A-1 and A1 are different).
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def attachment_label_matches(text, label):
    """A partial word or a near-matching identifier cannot confirm an attachment."""
    return bool(_literal_label(label)) and _literal_label(text) == _literal_label(label)


def _valid_area(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def _valid_attachment(edge, explicit):
    if not isinstance(edge, dict) or edge.get("direction") not in (
        "a_to_b",
        "b_to_a",
        "both",
        "unknown",
    ):
        return False
    ids = edge.get("connector_ids")
    if explicit and edge.get("reasons") != []:
        return False
    if not isinstance(ids, list) or not 1 <= len(ids) <= (1 if explicit else 16):
        return False
    if not all(isinstance(x, str) and re.fullmatch(r"[0-9]{1,10}", x) for x in ids):
        return False
    path = edge.get("path")
    if not isinstance(path, list) or not 2 <= len(path) <= 256:
        return False
    if not all(
        isinstance(p, list)
        and len(p) == 2
        and all(type(n) in (float, int) and 0 <= n <= 1 for n in p)
        for p in path
    ):
        return False
    head_flags = []
    for key, p in (("a", path[0]), ("b", path[-1])):
        node = edge.get(key)
        if not isinstance(node, dict) or not _valid_area(node.get("box")):
            return False
        name = node.get("label")
        if (
            not isinstance(name, str)
            or len(name) > 240
            or not isinstance(node.get("id"), str)
        ):
            return False
        if explicit:
            if not name.strip() or node.get("attachment") != "explicit":
                return False
            if type(node.get("site")) is not int or not 0 <= node["site"] <= 7:
                return False
            marker = node.get("marker")
            if marker not in (
                "arrow",
                "stealth",
                "triangle",
                "oval",
                "diamond",
                "none",
            ):
                return False
            head_flags.append(marker in ("arrow", "stealth", "triangle"))
            if not re.fullmatch(r"[0-9]{1,10}", node["id"]):
                return False
            left, t, r, b = node["box"]
            if not (left - 0.01 <= p[0] <= r + 0.01 and t - 0.01 <= p[1] <= b + 0.01):
                return False
            if (
                abs((p[0] - left) / (r - left) - 0.5) < 0.15
                and abs((p[1] - t) / (b - t) - 0.5) < 0.15
            ):
                return False
    if not explicit:
        return True
    direction = ("unknown", "a_to_b", "b_to_a", "both")[
        2 * head_flags[0] + head_flags[1]
    ]
    return (
        len({int(ids[0]), int(edge["a"]["id"]), int(edge["b"]["id"])}) == 3
        and edge["direction"] == direction
        and path[0] != path[-1]
        and _literal_label(edge["a"]["label"]) != _literal_label(edge["b"]["label"])
    )


def attachment_records(row, include_leads=False):
    """Do not mix the original slide number, visible PDF page or revision."""
    data = row.get("attachments")
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data.get("version") != 1
    ):
        return []
    if data.get("render_checked") is not True:
        return []
    if any(
        type(d.get(k)) is not int or d[k] < 1
        for d in (data, row)
        for k in ("slide", "page")
    ):
        return []
    if not all(
        row.get(k) and row[k] == data.get(k)
        for k in ("source", "revision", "slide", "page")
    ):
        return []
    if not row.get("deck", "").lower().endswith(".pptx"):
        return []
    fields = row.get("text", "").split(" | ", 1)
    if len(fields) < 2:
        return []
    visible = _literal_label(fields[1].rsplit(" | ", 1)[0])
    result = []
    used = set()
    for kind in ("certified", "leads") if include_leads else ("certified",):
        links = data.get(kind, [])
        if not isinstance(links, list) or len(links) > 256:
            return []
        for edge in links:
            if (
                kind == "certified"
                and isinstance(edge, dict)
                and isinstance(edge.get("connector_ids"), list)
            ):
                for sid in edge["connector_ids"]:
                    if not isinstance(sid, str) or sid in used:
                        return []
                    used.add(sid)
            if _valid_attachment(edge, kind == "certified") and all(
                re.search(
                    r"(?<!\w)"
                    + re.escape(_literal_label(edge[s]["label"]))
                    + r"(?!\w)",
                    visible,
                )
                for s in ("a", "b")
            ):
                result.append((kind, edge))
    return result


def attachment_summary(kind, edge):
    return dict(
        attachment="explicit" if kind == "certified" else "unverified",
        connector_ids=edge["connector_ids"],
        a=edge["a"]["label"],
        b=edge["b"]["label"],
        direction=edge["direction"] if kind == "certified" else "unknown",
        tips_percent=[
            [round(v * 100, 2) for v in p] for p in (edge["path"][0], edge["path"][-1])
        ],
    )


def _evidence_query(question, row):
    """Only remove scope words the host already checked. Preserve all qualifiers."""
    text = _literal_label(question).rstrip(" ?!.")
    deck = re.escape(_literal_label(row["deck"]))
    pin = rf"(?:slide|page)\s*#?\s*{row['slide']}\b"
    scope = rf"(?:{deck}(?:\s+{pin})?|{pin}(?:\s+(?:in|of)\s+{deck})?)"
    text = re.sub(rf"^(?:(?:in|on)\s+)?{scope}\s*[:,\-]?\s+", "", text)
    text = re.sub(rf"\s+(?:in|on)\s+{scope}$", "", text)
    # Mid-sentence scopes follow a question noun. They must name the
    # actual selected slide/file, never an arbitrary text fragment.
    text = re.sub(rf"^((?:which|what) [a-z]+) (?:in|on) {scope} +", r"\1 ", text)
    title = _literal_label(row.get("title", ""))
    if title:
        text = re.sub(
            rf'^(?:in|on) (?:the )?["“]?{re.escape(title)}["”]?(?: diagram| slide| chart)?[,\-:] +',
            "",
            text,
        )
    return text.removeprefix("please ")


def _attachment_match(text, source, dest, directed, arrow, both=False, axis=""):
    """Verify one scoped proposition against a single observed edge.

    Every expression consumes the entire request. X and Y are literal shape
    captions. A one-ended lookup can return multiple observed neighbors.
    """

    def label(name):
        literal = re.escape(_literal_label(name))
        return rf'(?:{literal}|"{literal}"|“{literal}”)'

    a, b = label(source), label(dest)
    noun = r"(?:what|who|which (?:shapes?|nodes?|box(?:es)?|steps?|labels?|items?|endpoints?|subjects?|stages?|process(?:es)?|blocks?))"
    direct = r"(?:directly )?"
    article = r"(?:(?:the|an?) )?(?:direct )?"
    any_link = r"(?:line|link|connector|connection|path)"
    facing = r"(?:to|into|towards?)"
    tests = [
        rf"(?:is|are) {a} {direct}(?:connected|linked|joined) (?:by {article}{any_link} )?(?:to|with) {b}",
        rf"(?:are|do) {a} and {b} {direct}(?:connect|connected|linked|joined)",
        rf"does {a} {direct}(?:connect|link) (?:to|with) {b}",
        rf"(?:is there )?{article}{any_link} (?:between|joining|connecting|linking) {a} (?:and|to|with) {b}",
        rf"{noun} (?:(?:is |are )?{direct}(?:connected|linked|joined)|{direct}(?:connects?|links?)) (?:to|with) {a}",
        rf"(?:{noun}|where) does {a} {direct}(?:connect|link)(?: to)?",
        rf"(?:show|list|find) (?:the )?(?:connections|links|connectors) (?:to|for|of) {a}",
        rf"{noun} (?:has|have) {article}{any_link} with {a}",
        rf"{noun} (?:is|sits) (?:at|on) the other end of {article}{any_link} attached to {a}",
    ]
    # A question about a path to a node must never return a path out of
    # that node. Unmarked strokes establish adjacency only.
    if directed or not arrow:
        tests += [
            rf"{noun} (?:has|have) {article}{any_link} to {b}",
            rf"{noun} (?:is|sits) (?:at|on) the other end of {article}{any_link} from {a}",
        ]
    if both:
        tests += [
            rf"are {a} and {b} (?:linked|connected) in both directions",
            rf"(?:is there )?{article}(?:bidirectional|two-way) (?:arrow|connection|connector) between {a} and {b}",
        ]
    if arrow:
        tests += [rf"(?:is there )?{article}arrow between {a} and {b}"]
    if directed:
        # Only accept a compass term for a straight, nearly axis-aligned shaft.
        step = rf"(?:(?:{axis}) )?" if axis else ""
        heading = rf"(?:(?:{axis})(?:ward|wards|-pointing)? )?" if axis else ""
        shaft = rf"{article}{heading}arrows?"
        from_a = rf"{shaft} (?:from|leaving|starting at|coming from|out of) {a}"
        tests += [
            rf"does {a} {direct}(?:point|lead|send {shaft}) {step}{direct}{facing} {b}",
            rf"(?:is there )?{from_a} {direct}{facing} {b}",
            rf"does {shaft} (?:point|go|lead|run) from {a} {direct}{facing} {b}",
            rf"does {from_a} (?:point|go|lead|run) {step}{direct}{facing} {b}",
            rf"{a} *(?:→|->) *{b}",
            rf"{b} *(?:←|<-) *{a}",
            rf"{noun} (?:does {from_a} (?:reach|enter|target)|(?:is|are) (?:targeted|reached) by {from_a})",
            rf"{noun} (?:has|have|sends?) {shaft} (?:going |pointing )?{facing} {b}",
            rf"{noun} (?:receives?|gets?|takes?) {shaft} {direct}from {a}",
            rf"(?:{noun}|where) does (?:{from_a}|{a}) (?:point|go|lead|end|terminate|finish)(?: {axis})?(?: (?:to|at|in|on))?",
            rf"{noun} (?:is|are) pointed to by {a}",
            rf"{noun} (?:points?|sends? {shaft}) {facing} {b}",
            rf"{noun} (?:is|sits) at the (?:end|tip|head) of {from_a}",
        ]
    return any(re.fullmatch(p, text) for p in tests)


def _shaft_axis(edge, reverse):
    path = edge["path"]
    if len(path) != 2:
        return ""
    start, end = path[::-1] if reverse else path
    x, y = end[0] - start[0], end[1] - start[1]
    if abs(x) < 0.025 * abs(y):
        return "up" if y < 0 else "down"
    if abs(y) < 0.025 * abs(x):
        return "left" if x < 0 else "right"
    return ""


def verified_attachments(row, question):
    """Return only observations that satisfy the full literal request."""
    q = _evidence_query(question, row)
    result = []
    for kind, edge in attachment_records(row):
        a, b = edge["a"]["label"], edge["b"]["label"]
        direction = edge["direction"]
        for x, y, d in ((a, b, "a_to_b"), (b, a, "b_to_a")):
            if _literal_label(x) not in q and _literal_label(y) not in q:
                continue
            if _attachment_match(
                q,
                x,
                y,
                direction in (d, "both"),
                direction != "unknown",
                direction == "both",
                _shaft_axis(edge, d == "b_to_a"),
            ):
                result.append(attachment_summary(kind, edge))
                break
    return result


def visual_relation(question):
    """Scope the optional evidence policy to requests about visible connections."""
    text = _literal_label(re.sub(r"\S+\.(?:pptx|pdf)\b", " ", question, flags=re.I))
    if re.search(r"→|←|->|<-|\b(?:arrows?|arrowheads?|connectors?)\b", text):
        return True
    text = re.sub(r"\b(?:percentage|basis|data|decimal) points?\b", "values", text)
    if re.search(
        r"\b(?:url|hyperlink|connected users|flowchart title)\b"
        r"|\b(?:api (?:endpoint|url)|endpoint (?:for|of) (?:the )?api)\b"
        r"|\blink to (?:the )?.{0,36}\b(?:portal|website)\b"
        r"|\bconnected to (?:the )?(?:vpn|wi-?fi|internet)\b"
        r"|\b(?:chart|graph|plot|legend|series)\b.*\blines?\b"
        r"|\blines?\b.*\b(?:chart|graph|plot|legend|series)\b",
        text,
    ):
        return False
    text = re.sub(r"\bline (?:charts?|graphs?|items?)\b", "chart", text, flags=re.I)
    return bool(
        re.search(
            r"\b(?:flowcharts?|elbows?|"
            r"pointed to by|connection with|(?:line|path|wire) attached to|"
            r"(?:point|lead|leads|goes|go|joined|connected|linked) (?:directly )?(?:to|into|by)|"
            r"(?:feeds?|feeding|flows?|flowing) (?:directly )?(?:into|to|from)|"
            r"(?:links?|connections?) (?:for|of)|"
            r"(?:do|does|where|what|which|who|are)\b.{0,120}\b(?:connect|link|go|lead|point)(?=\s*(?:(?:in|on)\b.{0,96})?[?.!]*$)|"
            r"(?:bent|curved|dotted|dashed|diagonal|horizontal|vertical|faint|solid|thin|colored) (?:lines?|paths?|leaders?|strokes?|pointers?|arcs?|curves?)|"
            r"(?:lines?|paths?|links?|wires?|leaders?|pointers?|curves?|arcs?|connections?|branches|branch) (?:that bends?|from|to|between|leaving|leading|connecting|joining|meeting|entering|crossing|running)|"
            r"where does .{1,100} (?:point|lead)\b|"
            r"(?:connects?|connected|links?|linked) (?:directly )?(?:to|with)|"
            r"(?:points?|pointing) (?:directly )?(?:at|to|into|towards?|from)|"
            r"(?:trace|follow) (?:the )?(?:lines?|paths?|wires?|links?|connectors?)|"
            r"(?:what|which|where|who|are)\b.{0,100}\b(?:connects?|connected|linked|endpoint|leads? to|links?))\b",
            text,
            re.I,
        )
    )


def literal_span(text, i, n, label):
    """Check one PDFium hit for complete tokens and adjacent, same-line glyphs."""
    import math

    def continues(edge, neighbor, beyond, before):
        if not neighbor or neighbor.isspace():
            return False
        category = unicodedata.category(neighbor)
        if (
            neighbor.isalnum()
            or category.startswith("M")
            or category in ("Pc", "Sc", "Pd")
        ):
            return True
        if neighbor in "%‰‱°#@/\\+−":
            return True
        if neighbor in ".,٫٬" and edge.isdecimal():
            # Reject .5, 1.5 and 1,000. Allow a terminal period or list comma.
            return before or beyond.isdecimal()
        return neighbor in ".:’'" and edge.isalnum() and beyond.isalnum()

    try:
        if i < 0 or not 0 < n <= 256 or not isinstance(label, str) or not label.strip():
            return False
        total = text.count_chars()
        end = i + n
        if end > total:
            return False
        hit = text.get_text_range(i, n)
        # PDFium may insert or suppress characters. Don't map a different
        # string's offsets onto the internal character array.
        if len(hit) != n or _literal_label(hit) != _literal_label(label):
            return False
        if "\r" in hit or "\n" in hit or hit != hit.strip():
            return False
        for before, edge in ((True, hit[0]), (False, hit[-1])):
            length = min(2, i if before else total - end)
            if not length:
                continue
            side = text.get_text_range(i - length if before else end, length)
            if len(side) != length:
                return False
            if before:
                side = side[::-1]
            if continues(edge, side[0], side[1:], before):
                return False

        previous = None
        for j, char in enumerate(hit, i):
            if char.isspace():
                continue
            # A synthetic PDFium space can span an entire table column.
            # Loose glyph bounds include ascenders and descenders, so adjacent
            # capitals, punctuation and small letters share a baseline.
            left, bottom, right, top = text.get_charbox(j, loose=True)
            if not all(map(math.isfinite, (left, bottom, right, top))):
                return False
            height = top - bottom
            if height <= 0 or right < left:
                return False
            if previous:
                prev_right, low, high = previous
                scale = min(height, high - low)
                if min(high, top) - max(low, bottom) < 0.5 * scale:
                    return False
                if not -0.45 * scale <= left - prev_right <= scale:
                    return False
            previous = right, bottom, top
        return previous is not None
    except (IndexError, RuntimeError, ValueError, TypeError, OverflowError):
        return False


def _pdf_label_boxes(pdf, page_number, label):
    import pypdfium2 as pdfium

    lock = vars(pdfium).setdefault("_slide_pilot_render_lock", threading.Lock())
    boxes = []
    with lock, pdfium.PdfDocument(pdf) as doc:
        page = doc[page_number - 1]
        if page.get_rotation():
            return []
        x0, y0, x1, y1 = page.get_bbox()
        w, h = x1 - x0, y1 - y0
        text = page.get_textpage()
        search = text.search(label, match_whole_word=True)
        for _ in range(128):
            if len(boxes) >= 32:
                break
            span = search.get_next()
            if not span:
                break
            i, n = span
            if not literal_span(text, i, n, label):
                continue
            count = text.count_rects(i, n)
            if not 1 <= count <= 8:
                continue
            rects = [text.get_rect(j) for j in range(count)]
            left, b, r, t = zip(*rects)
            box = [
                (min(left) - x0) / w,
                (y1 - max(t)) / h,
                (max(r) - x0) / w,
                (y1 - min(b)) / h,
            ]
            if _valid_area(box):
                boxes.append(box)
    return boxes


def locate_label(row, label, size, pdf=None):
    """Return literal text positions. OCR matches are suggestions, never proof."""
    if (
        not isinstance(label, str)
        or not label.strip()
        or len(label) > 100
        or "\x00" in label
    ):
        return []
    if pdf is not None:
        try:
            boxes = _pdf_label_boxes(pdf, row["page"], label.strip())
            if boxes:
                return [("PDF text", b) for b in boxes]
        except (
            ImportError,
            OSError,
            ValueError,
            RuntimeError,
            IndexError,
            ZeroDivisionError,
        ):
            pass
    scale = 2400 / max(size)
    w, h = (round(v * scale) for v in size)
    boxes = []
    words = _literal_label(label).split()
    if not isinstance(row.get("ocr_boxes"), list):
        return []
    items = row["ocr_boxes"][:256]
    for i in range(len(items) - len(words) + 1):
        span = items[i : i + len(words)]
        if any(
            not isinstance(v, list) or len(v) != 5 or not isinstance(v[0], str)
            for v in span
        ):
            continue
        if [_literal_label(v[0]) for v in span] != words:
            continue
        if not all(
            type(n) in (int, float) and 0 <= n <= 2400 for v in span for n in v[1:]
        ):
            continue
        if any(
            abs(a[2] + a[4] / 2 - b[2] - b[4] / 2) > max(a[4], b[4]) * 0.65
            or not -a[3] * 0.15 <= b[1] - a[1] - a[3] <= max(a[4], b[4]) * 2
            for a, b in zip(span, span[1:])
        ):
            continue
        box = [
            min(s[1] for s in span) / w,
            min(s[2] for s in span) / h,
            max(s[1] + s[3] for s in span) / w,
            max(s[2] + s[4] for s in span) / h,
        ]
        if _valid_area(box):
            boxes.append(("OCR", box))
    return boxes[:32]


def label_region(box):
    """Include surrounding row / caption context. Coordinates are percentages."""
    left, t, r, b = box
    x = max(0.09, (r - left) * 0.35)
    y = max(0.075, (b - t) * 1.65)
    return [
        round(v * 100, 3)
        for v in (max(0, left - x), max(0, t - y), min(1, r + x), min(1, b + y))
    ]


def _guard_endpoints(rows, text):
    """Look for a whole endpoint in the allowed pages, including unnamed diagrams.

    Geometric leads may trigger abstention. The independent answer verifier still
    has to reject them. Use the endpoints of actual paths, not every OCR word.
    """
    # Scope words and slide numbers are not participants in a transfer.
    text = re.sub(r"\b(?:(?:in|on|of) )?(?:slide|page) #?\d+\b", "", text)
    text = re.sub(r"^(?:in|on)\b|\b(?:in|on)[?.!]*$", "", text)
    for row in rows:
        for _, edge in attachment_records(row, include_leads=True):
            for side in ("a", "b"):
                label = _literal_label(edge[side]["label"])
                if label and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text):
                    return True
        graph = row.get("connections")
        if not isinstance(graph, dict) or not all(
            row.get(k) and row[k] == graph.get(k) for k in ("page", "revision")
        ):
            continue
        paths, nodes = graph.get("paths"), graph.get("nodes")
        if not isinstance(paths, list) or not isinstance(nodes, list):
            continue
        ids = {
            p[k]
            for p in paths
            if isinstance(p, dict)
            for k in ("a", "b")
            if type(p.get(k)) in (str, int)
        }
        for n in nodes:
            if not isinstance(n, dict) or type(n.get("id")) not in (str, int):
                continue
            if n["id"] in ids and isinstance(n.get("label"), str):
                label = _literal_label(n["label"])
                if label and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text):
                    return True
    return False


def guard_relationship(question, rows):
    """Should the evidence-only policy handle this request in its validated scope?"""
    text = _literal_label(re.sub(r"\S+\.(?:pptx|pdf)\b", " ", question, flags=re.I))
    if re.search(r"→|←|↔|->|<-|=>|⇢|⇒|⟶", text):
        return True
    # A numeric node name can include a percent sign. Resolve explicit
    # directional predicates before excluding questions about values.
    if re.search(
        r"\b(?:joined (?:to|with)|leads? (?:directly )?towards?|"
        r"arrows? (?:drawn|originat\w*|next to|starting|going|running)|"
        r"(?:direct|drawn|visible) connection|"
        r"(?:linked|connected|connects?) (?:to|with) [^?]{0,80}?\b(?:nodes?|box(?:es)?|shapes?|labels?|steps?))\b",
        text,
    ):
        return True

    # Ungated names such as 'arrow', 'connector' and 'link' also occur in
    # companies, hardware and inventory. Keep a noun with a visual qualifier,
    # a direction, a reference to a path or a question about its endpoints.
    if re.search(
        r"\b(?:arrowheads?|arrows?(?=[?.!]*$)|(?:arrows?|connectors?) (?:enter|exit|leave|land|originate|terminate|begin|branch|reach|join|touch|meet|lead|start|end)s?|directly connects?|(?:arrows?|connectors?|links?) "
        r"(?:from|into|between|leaving|entering|joining|linking|connecting|point\w*|goes|running|heading|ends?|starts?|leads?|aimed|targets?|crossing|that|which)|"
        r"(?:arrows?|connectors?) (?:to|at|out of|is visible|visible|go|reach|does|run|links?|connects?|labeled|labelled|coming|towards?|attached to|directly from)|"
        r"(?:dashed|dotted|solid|curved|bent|diagonal|horizontal|vertical|faint|red|blue|green|black|white|yellow|direct|outgoing|incoming) (?:arrows?|connectors?)|"
        r"(?:draw|follow|trace|sends?|receives?|gets?|has) (?:an? |the )?(?:arrows?|connectors?)|"
        r"(?:where|which way|what direction) .{0,80}\b(?:arrows?|connectors?)\b.{0,70}\b(?:go|point|lead|start|begin|end|land|stop|terminate|originate))\b",
        text,
    ):
        return True
    # Explicit stroke counts and paths ask about relationships. Even
    # verified neighbors are a lower bound, never a certified count.
    if re.search(
        r"\bhow many (?:[a-z]+ ){0,2}(?:arrows?|connectors?|lines?|paths?|nodes?|boxes|connections?) "
        r"(?:enter|exit|leave|lead|branch|terminate|end|start|point|run|connect|link|attach|join|go|flow|come|are (?:drawn|attached|connected))\b"
        r"|\bhow many (?:arrows|connections) does .{1,80} have\b"
        r"|\bwhich (?:step|box|node) (?:follows|precedes)\b.{0,80}\b(?:diagram|flowchart)\b",
        text,
    ):
        return True
    # Strip ambiguous nouns before consulting the existing direction and
    # line grammar. Avoid mistaking a value, time or chart for a path.
    if re.search(
        r"\b(?:how (?:much|many|long|often|far|large|big|wide)|when|what (?:size|date|day|time|month|year|price|cost|percentage|percent|rate|value|number|quantity|amount)|"
        r"(?:title|heading|caption) (?:on|of|for)|(?:percentage|basis|data|decimal) points?|"
        r"(?:line|bar|pie|area|scatter) (?:chart|graph|plot)s?|trend ?lines?|"
        r"hyperlinks?|urls?|websites?|web ?pages?|portals?|chain links?|links? in stock|"
        r"api .{0,60}endpoints?|endpoints? .{0,60}api)\b|\d\s*%",
        text,
    ):
        return False
    if re.search(
        r"\b(?:upstream|downstream) (?:of|from)\b|"
        r"\b(?:points?|pointing|leads?|goes|go) (?:straight |diagonally )?"
        r"(?:up|down|left|right|upwards?|downwards?) (?:to|towards?|into)\b|"
        r"\b(?:links?|connections?|connectors?|paths?|lines?) (?:to|with|linking|attached to)\b|"
        r"\b(?:links?|connections?|connectors?) (?:for|of)\b|"
        r"\b(?:are|do) .{1,100} and .{1,100} (?:directly )?(?:joined|linked|connected|connect)\b|"
        r"\b(?:where|what|which .{1,32}) does .{1,80} (?:directly )?link[?.!]*$|"
        r"\b(?:what|who|which) (?:directly )?links?\b|"
        r"\b(?:does|do) .{1,80} (?:directly )?link (?:to|with)\b|"
        r"\b(?:trace|follow|list|show|find) (?:the )?(?:links?|connections?|connectors?)\b",
        text,
    ):
        return True
    rest = re.sub(r"\b(?:arrows?|connectors?|links?|flowcharts?)\b", "object", text)
    rest = re.sub(r"\b(?:org|organi[sz]ational|flow) chart\b", "diagram", rest)
    if visual_relation(rest):
        return True

    # A transfer verb alone is weak. Ask for the recipient/source, or state
    # a proposed handoff. Require diagram language or a scoped endpoint.
    transfer = (
        r"(?:sends?|sent|receives?|received|gets?|got|routes?|routed|forwards?|forwarded|"
        r"passes|pass|passed|transfers?|transferred|delivers?|delivered|"
        r"hands? (?:off|over)|feeds?|fed|supplies|supply|supplied|takes?|gives?|ships?|shipped)"
    )
    if re.search(
        r"\b(?:where|what|which .{1,32}) does .{1,60} (?:end|finish|terminate)\b", text
    ):
        return _guard_endpoints(rows, text)
    if not re.search(rf"\b{transfer}\b", text):
        return False
    if not re.search(
        rf"\b(?:where|who|whom|which (?:box|node|step|stage|process|block|team|system))\b.{{0,95}}\b{transfer}\b|"
        rf"\b(?:does|do|did|is|are|what|which|can)\b.{{0,95}}\b{transfer}\b.{{0,95}}\b(?:to|from|by|into|via|through)\b",
        text,
    ):
        return False
    if re.search(
        r"\b(?:diagram|flowchart|workflow|flow chart|process map|node|box)\b", text
    ):
        return True
    return _guard_endpoints(rows, text)

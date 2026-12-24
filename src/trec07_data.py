"""Build a labeled text table from the raw TREC 2007 public corpus."""

import hashlib
import html
import re
import unicodedata
from email import policy
from email.errors import MessageError
from email.message import EmailMessage
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd


_COLUMNS = ("id", "label", "subject", "body", "text", "fingerprint", "parse_issue")
_HIDDEN_TAGS = {"head", "script", "style", "template"}
_BLOCK_TAGS = {
    "article", "blockquote", "br", "dd", "div", "dl", "dt", "h1", "h2",
    "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "section",
    "table", "td", "th", "tr", "ul",
}
_INVISIBLE_CHARACTERS = str.maketrans("", "", "\x00\u00ad\u200b\ufeff")


class _VisibleHtml(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden_tag: str | None = None

    def handle_starttag(self, tag, attrs):
        if self.hidden_tag is None:
            if tag in _HIDDEN_TAGS:
                self.hidden_tag = tag
            elif tag in _BLOCK_TAGS:
                self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == self.hidden_tag:
            self.hidden_tag = None
        elif self.hidden_tag is None and tag in _BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.hidden_tag is None:
            self.parts.append(data)


def _html_to_text(source: str) -> tuple[str, bool]:
    parser = _VisibleHtml()
    try:
        parser.feed(source)
        parser.close()
    except (AssertionError, ValueError):
        # Some old messages contain broken HTML declarations.
        visible_source = re.sub(
            r"<(head|script|style|template)\b[^>]*>.*?(?:</\1\s*>|\Z)",
            " ", source, flags=re.IGNORECASE | re.DOTALL,
        )
        return html.unescape(re.sub(r"<!--.*?-->|<[^>]*>", " ", visible_source, flags=re.DOTALL)), True
    return "".join(parser.parts), False


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).translate(_INVISIBLE_CHARACTERS).split())


def _decode_part(part: EmailMessage) -> tuple[str, bool]:
    payload = part.get_payload(decode=True)
    if payload is None:
        return "", False

    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset), False
    except (LookupError, UnicodeError):
        try:
            return payload.decode("utf-8"), True
        except UnicodeError:
            return payload.decode("cp1252", errors="replace"), True


def _extract_body(message: EmailMessage) -> tuple[str, list[str]]:
    issues: list[str] = []
    # Try the plain alternative first, with HTML available for HTML-only email or empty plain parts.
    for content_type in ("plain", "html"):
        part = message.get_body(preferencelist=(content_type,))
        if part is None:
            continue

        body, fallback_encoding = _decode_part(part)
        if fallback_encoding:
            issues.append("encoding_fallback")
        if part.defects:
            issues.append("mime_defect")

        if content_type == "html":
            body, fallback_html = _html_to_text(body)
            if fallback_html:
                issues.append("html_fallback")

        body = _normalize(body)
        if body:
            return body, issues

    return "", [*issues, "no_text_body"]


def _extract_text(raw_message: bytes, parser: BytesParser) -> tuple[str, str, str | None]:
    try:
        message = parser.parsebytes(raw_message)
    except (MessageError, RecursionError, ValueError):
        return "", "", "mime_parse_error"

    issues = ["mime_defect"] if message.defects else []
    try:
        subject = _normalize(str(message.get("Subject", "")))
    except (MessageError, RecursionError, ValueError):
        subject = ""
        issues.append("subject_parse_error")

    try:
        body, body_issues = _extract_body(message)
        issues.extend(body_issues)
    except (MessageError, RecursionError, ValueError):
        body = ""
        issues.append("body_parse_error")

    return subject, body, ";".join(dict.fromkeys(issues)) or None


def load_corpus(corpus_dir: Path) -> pd.DataFrame:
    """Read raw mail in full/index order and retain labels, visible text and parsing status.

    A fingerprint ignores case and whitespace variations in the extracted text.
    An empty text has an empty fingerprint. File-system errors are surfaced so
    missing raw files cannot silently alter the experimental population.
    """
    corpus_dir = Path(corpus_dir)
    index_path = corpus_dir / "full" / "index"
    parser = BytesParser(policy=policy.default)
    records = []
    ids: set[str] = set()

    with index_path.open(encoding="ascii") as index:
        for line_number, line in enumerate(index, start=1):
            fields = line.split()
            if len(fields) != 2 or fields[0] not in {"spam", "ham"}:
                raise ValueError(f"Invalid TREC label or path in {index_path}:{line_number}")

            label, relative_path = fields
            message_id = Path(relative_path).name
            if not re.fullmatch(r"inmail\.\d+", message_id) or message_id in ids:
                raise ValueError(f"Invalid or repeated message ID in {index_path}:{line_number}")
            ids.add(message_id)

            raw_message = (corpus_dir / "data" / message_id).read_bytes()
            subject, body, parse_issue = _extract_text(raw_message, parser)
            text = " ".join(filter(None, (subject, body)))
            fingerprint = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest() if text else ""
            records.append((message_id, label, subject, body, text, fingerprint, parse_issue))

    return pd.DataFrame.from_records(records, columns=_COLUMNS)

import re
from urllib.parse import unquote, urlparse


def image_issue(image):
    if image.get("input_usable") is False and image.get("input_issue"):
        return image["input_issue"]
    if image.get("width", 999) <= 8 and image.get("height", 999) <= 8:
        return "tracking_pixel"
    url = unquote(str(image.get("url") or "")).lower()
    parsed = urlparse(url)
    name = parsed.path.rsplit("/", 1)[-1]
    if parsed.hostname == "web-static.archive.org" and "/_static/" in parsed.path:
        return "archive_interface"
    if re.fullmatch(r"(?:favicon[^/]*|wayback-toolbar[^/]*|back-button\.[a-z]+|user-icon\.[a-z]+)", name):
        return "website_interface"
    return None


def usable_images(record):
    return [image for image in record.get("images", []) if image.get("input_usable") is not False and not image_issue(image)]


def article_url_key(url):
    value = str(url or "").strip()
    if not value:
        return None
    parsed = urlparse(value if "://" in value else "https://" + value)
    return parsed.netloc.casefold().removeprefix("www."), parsed.path.rstrip("/"), parsed.query

def article_body_issue(record):
    text = str(record.get("text") or "").strip()
    if not text:
        return "missing_body"
    url = str(record.get("news_url") or "")
    parsed = urlparse(url if "://" in url else "https://" + url)
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    if host.startswith("pinterest.") or ".pinterest." in host:
        return "social_bookmark_page"
    if "/board/" in parsed.path or "/readmessage" in parsed.path:
        return "discussion_page_not_article"
    compact = " ".join(text.casefold().split())
    if "when autocomplete results are available" in compact and "log in sign up" in compact:
        return "website_interface"
    if compact.count("credit:") >= 3 and len(compact.split()) < 120:
        return "image_credits_not_article"
    if compact.startswith("newsx is india") and len(compact.split()) < 80:
        return "publisher_description"
    if compact.startswith("skip to content latest oscars news"):
        return "current_news_index"
    return None

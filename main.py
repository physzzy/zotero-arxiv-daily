"""Run the pinned upstream core with existing repository settings and local AI."""

import argparse
from datetime import date, datetime
import re
import os
import sys
import tempfile
import threading
import time

from construct_email import BEIJING, already_sent, delivery_history, delivery_state, receipt, send_email
from llm import LocalChatClient

UPSTREAM_REVISION = "35c23ec44617b7595b30ac8e5bf4326c6cfd2336"


def build_config(env=None):
    from omegaconf import OmegaConf

    env = os.environ if env is None else env
    required = ["ZOTERO_ID", "ZOTERO_KEY", "ARXIV_QUERY", "SMTP_SERVER",
                "SMTP_PORT", "SENDER", "RECEIVER", "SENDER_PASSWORD"]
    missing = [key for key in required if not env.get(key, "").strip()]
    if missing:
        raise ValueError("Missing configuration names: " + ", ".join(missing))
    limit = int(env.get("MAX_PAPER_NUM") or 100)
    if limit == -1:
        limit = sys.maxsize
    if limit <= 0:
        raise ValueError("MAX_PAPER_NUM must be -1 or a positive integer")
    return OmegaConf.create({
        "zotero": {"user_id": env["ZOTERO_ID"], "api_key": env["ZOTERO_KEY"],
                   "include_path": None, "ignore_path": None},
        "source": {"arxiv": {"category": env["ARXIV_QUERY"].split("+"), "include_cross_list": False}},
        "email": dict(sender=env["SENDER"], receiver=env["RECEIVER"],
                      smtp_server=env["SMTP_SERVER"], smtp_port=int(env["SMTP_PORT"]),
                      sender_password=env["SENDER_PASSWORD"]),
        "llm": {"api": {"key": "local-only", "base_url": "http://127.0.0.1:1/v1"},
                "api_mode": "chat_completion", "generation_kwargs": {"model": "local-qwen", "max_tokens": 512},
                "language": env.get("LANGUAGE") or "English"},
        "reranker": {"local": {"model": "avsolatorio/GIST-small-Embedding-v0", "encode_kwargs": {}}},
        "executor": {"debug": False, "send_empty": True,
                     "max_paper_num": limit, "source": ["arxiv"], "reranker": "local"},
    })


def filter_corpus(corpus, patterns):
    if not patterns:
        return corpus
    from gitignore_parser import parse_gitignore

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ignore") as stream:
        stream.write(patterns)
        stream.flush()
        matcher = parse_gitignore(stream.name, base_dir="./")
        # Preserve the legacy collection separator and gitignore negation rules.
        return [paper for paper in corpus if not any(matcher(path.replace("/", " / ")) for path in paper.paths)]


def fetch_corpus(executor, *, sleep=time.sleep):
    from loguru import logger

    for attempt in range(3):
        try:
            corpus = executor.fetch_zotero_corpus()
            corpus = filter_corpus(corpus, os.environ.get("ZOTERO_IGNORE", ""))
            if not corpus:
                raise ValueError("No usable Zotero abstracts after filtering")
            return corpus
        except Exception as exc:
            # Report only type/status, never the Zotero configuration or key.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            transient = status in {429, 500, 502, 503, 504} or type(exc).__name__ in {"ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout"}
            if not transient or attempt == 2:
                raise RuntimeError(f"Zotero retrieval failed ({type(exc).__name__}, HTTP {status})") from None
            logger.warning("Transient Zotero failure; retrying in {}s", 15 * (attempt + 1))
            sleep(15 * (attempt + 1))



class ListingError(RuntimeError):
    pass


_last_download = 0.0
_download_lock = threading.Lock()


def pace():
    global _last_download
    with _download_lock:
        time.sleep(max(0.0, 15.2 - (time.monotonic() - _last_download)))
        _last_download = time.monotonic()


def fetch_page(url):
    import requests
    pace()
    response = requests.get(url, timeout=(12, 40), allow_redirects=False,
                            headers={"User-Agent": "zotero-arxiv-daily/1.1 (github.com/physzzy/zotero-arxiv-daily)"})
    if response.status_code != 200:
        raise ListingError(f"arXiv HTTP {response.status_code}")
    return response.content.decode("utf-8")


def parse_listing(body, day, *, latest=False, category=None, archive=False):
    """Trust a complete announcement for the requested calendar day only."""
    from lxml import html
    from zotero_arxiv_daily.protocol import Paper

    doc = html.fromstring(body)
    def clean(node):
        return " ".join(node.text_content().split())

    heading = doc.xpath("//h3[starts-with(normalize-space(.),'Showing new listings for')]") if latest else doc.xpath("//h1")
    fmt = "%A, %d %B %Y" if latest else "%a, %d %b %Y"
    marker = "Showing new listings for " if latest else " on "
    title = clean(heading[0]) if heading else ""
    if not latest and not title.startswith("Catchup results for "):
        raise ListingError("No dated announcement")
    if marker not in title or datetime.strptime(title.rsplit(marker, 1)[1], fmt).date() != day:
        raise ListingError("Wrong announcement date")
    totals = re.findall(r"Total of (\d+) entr(?:y|ies)\b", clean(doc))
    if not totals or len(set(totals)) != 1:
        raise ListingError("Missing or inconsistent total")
    entries = doc.xpath("//dl[@id='articles']/dt")
    if len(entries) != int(totals[0]):
        raise ListingError("Incomplete announcement page")
    if not entries:
        if latest or "No updates for " not in clean(doc):
            raise ListingError("Unconfirmed empty page")
        return {}, 0

    papers = {}
    section = None
    expected = seen = 0
    for node in doc.xpath("//dl[@id='articles']/*[self::h3 or self::dt]"):
        if node.tag == "h3":
            if seen != expected:
                raise ListingError("Short announcement section")
            m = re.fullmatch(r"(New|Cross|Replacement) submissions? \(showing (\d+) of (\d+) entr(?:y|ies)\s*\)", clean(node))
            if not m or m[2] != m[3]:
                raise ListingError("Unknown or paginated announcement")
            section, expected, seen = m[1], int(m[2]), 0
            continue
        if section is None:
            raise ListingError("Missing announcement section")
        seen += 1
        if section != "New":
            continue
        href = node.xpath(".//a[@title='Abstract']/@href")[0]
        if not re.fullmatch(r"/abs/\d{4}\.\d{4,5}(?:v\d+)?", href):
            raise ListingError("Invalid article link")
        pid = re.sub(r"v\d+$", "", href[5:])
        meta = node.xpath("following-sibling::*[1][self::dd]")[0]
        subjects = meta.xpath(".//*[contains(@class,'primary-subject')]")
        match = re.search(r"\(([\w.-]+)\)\s*$", clean(subjects[0])) if subjects else None
        if category:
            if not match:
                raise ListingError("Unknown primary subject")
            if match[1] != category:
                if archive:
                    continue
                raise ListingError("Primary subject mismatch")
        title = clean(meta.xpath(".//div[contains(@class,'list-title')]")[0]).removeprefix("Title:").strip()
        authors = [clean(x) for x in meta.xpath(".//div[contains(@class,'list-authors')]//a") if clean(x)]
        blocks = meta.xpath(".//p[contains(@class,'mathjax')]")
        abstract = clean(blocks[0]) if blocks else ""
        if not title or not authors or pid in papers:
            raise ListingError("Incomplete or duplicate article")
        papers[pid] = Paper(source="arxiv", title=title, authors=authors, abstract=abstract,
                            url=f"https://arxiv.org/abs/{pid}", pdf_url=f"https://arxiv.org/pdf/{pid}")
    if seen != expected:
        raise ListingError("Short final section")
    return papers, len(entries)


def parse_rss(body, day, category):
    """Fallback only. A dated, nonempty official feed can supply new papers."""
    from email.utils import parsedate_to_datetime
    from lxml import etree
    from zotero_arxiv_daily.protocol import Paper

    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    root = etree.fromstring(body.encode("utf-8"), parser)
    channel = root.find("channel")
    if root.tag != "rss" or channel is None or root.getroottree().docinfo.doctype:
        raise ListingError("Invalid RSS document")
    if channel.findtext("title") != f"{category} updates on arXiv.org":
        raise ListingError("Unexpected RSS category")
    if parsedate_to_datetime(channel.findtext("pubDate", "")).date() != day:
        raise ListingError("Wrong RSS date")
    papers = {}
    items = channel.findall("item")
    for item in items:
        if parsedate_to_datetime(item.findtext("pubDate", "")).date() != day:
            raise ListingError("Mixed RSS dates")
        kind = item.findtext("{http://arxiv.org/schemas/atom}announce_type")
        if kind in {"cross", "replace", "replace-cross"}:
            continue
        if kind != "new" or item.findtext("category") != category:
            raise ListingError("Unexpected RSS submission type")
        match = re.fullmatch(r"https?://arxiv\.org/abs/(\d{4}\.\d{4,5})(?:v\d+)?", item.findtext("link", ""))
        if not match:
            raise ListingError("Invalid RSS link")
        pid = match[1]
        desc = item.findtext("description", "").strip()
        parts = re.fullmatch(r"arXiv:" + re.escape(pid) + r"(?:v\d+)?\s+Announce Type:\s*new\s+Abstract:\s*(.+)", desc, re.S)
        title = " ".join(item.findtext("title", "").split())
        authors = [a.strip() for a in item.findtext("{http://purl.org/dc/elements/1.1/}creator", "").split(",") if a.strip()]
        abstract = " ".join(parts[1].split()) if parts else ""
        if not title or not abstract or not authors or pid in papers:
            raise ListingError("Incomplete or duplicate RSS paper")
        papers[pid] = Paper(source="arxiv", title=title, authors=authors, abstract=abstract,
                            url=f"https://arxiv.org/abs/{pid}", pdf_url=f"https://arxiv.org/pdf/{pid}")
    if not papers:
        raise ListingError("RSS cannot confirm an empty day")
    return papers, len(items)


def round_sources(day, categories, label, get):
    """Compare complete lists by ID. An unavailable source never votes for zero."""
    pages = {}
    results = {}
    for i, category in enumerate(categories, 1):
        seen, votes, totals = {}, {}, {}
        archive = category.split(".", 1)[0]
        paths = {
            "catchup": f"https://arxiv.org/catchup/{category}/{day}?abs=True",
            "list": f"https://arxiv.org/list/{category}/new",
            "archive": f"https://arxiv.org/catchup/{archive}/{day}",
            "plain": f"https://arxiv.org/catchup/{category}/{day}",
            "archive_full": f"https://arxiv.org/catchup/{archive}/{day}?abs=True",
            "archive_list": f"https://arxiv.org/list/{archive}/new",
            "rss": f"https://rss.arxiv.org/rss/{category}",
        }
        if archive == category:
            paths = {k: v for k, v in paths.items() if not k.startswith("archive")}
        for name, url in paths.items():
            if name == "plain" and seen and len(votes) == 3 and all(
                    ids == seen.keys() for ids in votes.values()) and all(p.abstract for p in seen.values()):
                break
            prefix = f"ANNOUNCEMENT {day} category={i} round={label} source={name}"
            try:
                if url not in pages:
                    pages[url] = None
                    pages[url] = get(url)
                if not pages[url]:
                    raise ListingError("Source unavailable")
                if name == "rss":
                    found, total = parse_rss(pages[url], day, category)
                else:
                    found, total = parse_listing(
                        pages[url], day, category=category, archive=name.startswith("archive"),
                        latest=name in {"list", "archive_list"})
                votes[name], totals[name] = set(found), total
                for pid, paper in found.items():
                    if pid not in seen or not seen[pid].abstract:
                        seen[pid] = paper
                print(f"{prefix} entries={total} new={len(found)}", flush=True)
            except Exception as exc:
                detail = str(exc) if isinstance(exc, ListingError) else type(exc).__name__
                print(f"{prefix} unavailable={detail}", flush=True)
        matching = {name for name, ids in votes.items() if ids == seen.keys()}
        # Require independent full ID sets. Two cached catchup variants alone
        # cannot prove a publication day has finished.
        listed = bool(matching & {"list", "rss", "archive_list"})
        grouped = any(name.startswith("archive") for name in matching)
        direct = bool(matching & {"catchup", "plain", "list", "rss"})
        published = any(totals.values())
        explicit_empty = not seen and {"catchup", "plain"} <= matching and grouped
        stable = len(matching) >= 2 and direct and (listed or grouped) and published
        agrees = bool(votes) and len(matching) == len(votes)
        ready = bool(stable and agrees and listed and (grouped or archive == category))
        if not seen:
            # A date in an empty catchup page does not prove arXiv posted.
            ready = bool(agrees and ((stable and listed and grouped) or (explicit_empty and day.weekday() >= 5)))
        results[i] = (seen, ready, explicit_empty, set(votes))
        print(f"COMPARE category={i} union={len(seen)} agreeing={len(matching)} "
              f"sources={len(votes)} ready={ready}", flush=True)
    return results


def deferred_day(day, get):
    from lxml import html
    try:
        doc = html.fromstring(get("https://info.arxiv.org/help/availability.html"))
        dates = [" ".join(li.text_content().split()) for li in doc.xpath("//li")]
        return day.strftime("%A %Y-%m-%d") in dates
    except Exception:
        return False


def fill_abstract(pid, paper, get):
    from lxml import html

    doc = html.fromstring(get("https://arxiv.org/abs/" + pid))
    ident = doc.xpath("//meta[@name='citation_arxiv_id']/@content")
    if not ident or re.sub(r"v\d+$", "", ident[0]) != pid:
        raise ListingError("Abstract identity mismatch")
    block = doc.xpath("//blockquote[contains(@class,'abstract')]")
    if not block:
        raise ListingError("No abstract")
    paper.abstract = " ".join(block[0].text_content().split()).removeprefix("Abstract:").strip()
    if not paper.abstract:
        raise ListingError("Empty abstract")


def daily_papers(config, day, *, audit=False, get=fetch_page, wait=time.sleep,
                 prepare=None, details=None, recheck=False):
    categories = list(dict.fromkeys(x.strip() for x in config.source.arxiv.category))
    if not categories or any(not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)?", x) for x in categories):
        raise ListingError("Invalid arXiv category configuration")
    details = details if details is not None else {}
    known = {i: {} for i in range(1, len(categories) + 1)}
    sources = set()
    missing = []
    empty_twice = set()
    first = True

    def collect(cycle):
        nonlocal first, missing, empty_twice
        observed = round_sources(day, categories, cycle, get)
        missing = []
        explicitly_empty = set()
        for i, (found, ready, empty, origins) in observed.items():
            sources.update(origins)
            for pid, paper in found.items():
                if pid not in known[i] or not known[i][pid].abstract:
                    known[i][pid] = paper
            if empty and not known[i]:
                explicitly_empty.add(i)
            if not ready or (not known[i] and first and not recheck) or known[i].keys() != found.keys():
                missing.append(i)
        empty_twice = explicitly_empty if first else empty_twice & explicitly_empty
        first = False

    def merged():
        articles = {}
        for batch in known.values():
            articles.update(batch)
        return articles

    collect(1)
    if missing and prepare is not None and not audit and not recheck:
        from concurrent.futures import ThreadPoolExecutor
        stop = threading.Event()

        def retry():
            if wait is time.sleep:
                if stop.wait(3600):
                    return
            else:
                wait(3600)
            collect(2)

        print(f"RETRY_PENDING categories={missing} delay_seconds=3600", flush=True)
        initial = [p for p in merged().values() if p.abstract]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(retry)
            try:
                if initial:
                    prepare(initial)
                future.result()
            finally:
                stop.set()
    articles = merged()
    for pid, paper in articles.items():
        if not paper.abstract:
            fill_abstract(pid, paper, get)
    if not articles and missing and len(empty_twice) == len(categories):
        # Never use a stale weekday page alone as evidence of a holiday.
        if day.weekday() >= 5 or deferred_day(day, get):
            missing = []
    if not articles and missing and audit:
        raise ListingError("Unverified empty day")
    details.update(category_counts=[len(batch) for batch in known.values()],
                   explicit_empty=len(empty_twice) == len(categories))
    print(f"ANNOUNCEMENT {day} new={len(articles)} counts={details['category_counts']} "
          f"missing={missing}", flush=True)
    return list(articles.values()), "+".join(sorted(sources)), missing


def enrich(paper):
    from zotero_arxiv_daily.retriever.arxiv_retriever import (
        _run_with_hard_timeout, _extract_text_from_html_worker, _extract_text_from_pdf_worker,
    )
    for label, fn, url in [
        ("HTML", _extract_text_from_html_worker, paper.url.replace("/abs/", "/html/")),
        ("PDF", _extract_text_from_pdf_worker, paper.pdf_url),
    ]:
        pace()
        try:
            paper.full_text = _run_with_hard_timeout(fn, (url,), timeout=75, operation=label,
                                                    paper_title=paper.title)
        except Exception:
            paper.full_text = None
        if paper.full_text:
            break


def check_runtime(executor, client, corpus, day, audit_days):
    """No SMTP. Exercise the exact daily parser, ranking and local model."""
    from zotero_arxiv_daily.protocol import Paper
    from zotero_arxiv_daily.construct_email import render_email

    prior = already_sent(day.isoformat())
    papers, source, missing = daily_papers(executor.config, day)
    if papers:
        paper = executor.reranker.rerank(papers, corpus)[0]
        enrich(paper)
    else:
        paper = Paper(source="arxiv", title="Local model compatibility check",
                      authors=["Test Author"], abstract="We find an edge state in a tight-binding model.",
                      url="https://example.org/local-model-check", pdf_url="https://example.org/local-model-check.pdf")
        paper = executor.reranker.rerank([paper], corpus)[0]
    if not paper.full_text:
        paper.full_text = "Compatibility test, Department of Physics. " + paper.abstract
    paper.generate_tldr(client, executor.config.llm)
    paper.generate_affiliations(client, executor.config.llm)
    if client.calls < 2 or client.failures or paper.tldr == paper.abstract:
        raise RuntimeError("Local AI compatibility check failed")
    if not paper.tldr or "TLDR:" not in render_email([paper]):
        raise RuntimeError("HTML compatibility check failed")
    counts = {day.isoformat(): len(papers)}
    for other in audit_days:
        if other != day:
            counts[other.isoformat()] = len(daily_papers(executor.config, other, audit=True)[0])
    return receipt("dry_run_ok", delivery_date=day.isoformat(), count=1,
                   zotero_count=len(corpus), announcement_count=len(papers), source=source,
                   daily_counts=counts, unverified_categories=missing, local_ai_calls=client.calls, upstream_revision=UPSTREAM_REVISION,
                   smtp_attempted=False, prior_smtp_accepted=prior)


def read_history(day):
    for attempt in range(3):
        try:
            return delivery_history(day)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def run(check=False):
    from loguru import logger
    from zotero_arxiv_daily.executor import Executor
    from zotero_arxiv_daily.construct_email import render_email

    logger.remove()
    logger.add(sys.stdout, level="INFO", backtrace=False, diagnose=False)
    day = datetime.now(BEIJING).date()
    delivery_date = day.isoformat()
    requested = os.environ.get("DELIVERY_DATE") or delivery_date
    # Only --check may compare past dates, without entering any mail path.
    audit_days = []
    if check:
        audit_days = list(dict.fromkeys(date.fromisoformat(s.strip()) for s in requested.split(",")))
        if len(audit_days) > 24 or any(not 0 <= (day - d).days <= 60 for d in audit_days):
            raise ValueError("Check at most 24 dates from the last 60 days")
    elif requested != delivery_date:
        raise ValueError("Only the current Beijing date is supported; historical sending is disabled")
    history = [] if check else read_history(delivery_date)
    accepted, sent, complete = delivery_state(history)
    if complete:
        return receipt("already_sent", delivery_date=delivery_date, count=len(sent))
    config = build_config()
    executor = Executor(config)
    client = LocalChatClient()
    executor.openai_client = client
    logger.info("Upstream revision: {}; free local Qwen summaries", UPSTREAM_REVISION)
    corpus = fetch_corpus(executor)
    if check:
        return check_runtime(executor, client, corpus, day, audit_days)
    prepared = {}

    def prepare(candidates):
        ranked = executor.reranker.rerank(candidates, corpus)[:config.executor.max_paper_num]
        ranked = [p for p in ranked if p.url.rsplit("/", 1)[-1] not in sent]
        for index, paper in enumerate(ranked, 1):
            if paper.url in prepared:
                cached = prepared[paper.url]
                paper.tldr, paper.affiliations = cached.tldr, cached.affiliations
                continue
            enrich(paper)
            for attempt in range(3):
                paper.generate_tldr(client, config.llm)
                if paper.tldr and paper.tldr != paper.abstract:
                    break
                if attempt == 2:
                    raise RuntimeError("Local model failed; digest was not sent")
                time.sleep(15 * (attempt + 1))
            paper.generate_affiliations(client, config.llm)
            prepared[paper.url] = paper
            logger.info("AI summary {}/{} complete", index, len(ranked))
        return ranked

    details = {}
    papers, source, missing = daily_papers(config, day, prepare=prepare,
                                            details=details, recheck=bool(history))
    count = len(papers)
    if not papers and missing:
        return receipt("pending_publication", delivery_date=delivery_date,
                       retry_needed=True, source=source, unverified_categories=missing,
                       category_counts=details["category_counts"], confirmed_empty=False)
    if papers:
        papers = prepare(papers)
    if not papers and accepted:
        return receipt("already_sent", delivery_date=delivery_date, count=len(sent),
                       retry_needed=bool(missing or not count), unverified_categories=missing,
                       category_counts=details["category_counts"])
    if count and not papers:
        raise RuntimeError("Ranking lost all papers")
    # Only a job started on the requested Beijing day can reach this point.
    # Processing a large confirmed issue can finish after midnight.
    if not papers and datetime.now(BEIJING).date() != day:
        raise RuntimeError("Empty delivery expired")
    if read_history(delivery_date) != history:
        raise RuntimeError("Delivery history changed while preparing digest")
    html = render_email(papers) if papers else (
        f"<h2>今日无新论文</h2><p>{delivery_date} 的订阅分类已复查，均无新增论文。</p>")
    if missing:
        warning = f"<p>分类 {', '.join(map(str, missing))} 重试后仍无法核实。本期仅列出已核实的论文。</p>"
        html = html.replace("<body>", "<body>" + warning, 1) if "<body>" in html else html + warning
    if accepted:
        notice = (f"<p>{delivery_date} 更新后补发。此前的零篇通知有误，请以本期为准。</p>"
                  if not sent else f"<p>{delivery_date} 补充更新，仅列出尚未发送的论文。</p>")
        html = html.replace("<body>", "<body>" + notice, 1) if "<body>" in html else notice + html
    return send_email(config, html, delivery_date=delivery_date, count=len(papers),
                      missing=missing, source=source, correction=bool(accepted),
                      paper_ids=[p.url.rsplit("/", 1)[-1] for p in papers],
                      category_counts=details["category_counts"], candidate_count=count,
                      zotero_count=len(corpus), retry_needed=bool(missing or not count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Validate runtime without sending email")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        run(check=args.check)
    except Exception as exc:
        receipt("failed", delivery_date=datetime.now(BEIJING).date().isoformat(), error_type=type(exc).__name__)
        print(f"Digest failed: {type(exc).__name__}", file=sys.stderr)
        sys.exit(1)

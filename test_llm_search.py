"""Run with: python3 -m unittest"""
import gzip
import json
import tracemalloc
import unittest
from unittest import mock

import httpx

import llm_search

CFG = llm_search.Config(base_url="https://llm.test/v1", api_key="k", model="m", max_steps=4)
SOLARIS = {"author": "Лем,Станислав:", "title": "Солярис", "ext": "fb2", "lang": "ru",
           "fields": ["Лем,Станислав:", "sf:", "Солярис", "", "0"]}
# Fake DNS: everything public except evil.test and one mixed answer set.
ADDRESSES = {"books.test": ["93.184.216.34"], "evil.test": ["10.0.0.5"],
             "mixed.test": ["93.184.216.34", "10.0.0.5"]}


def call(name, args, call_id="c1"):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": arguments}}]}


class _PageBody(httpx.AsyncByteStream):
    """A page body as a live stream, like a real transport: fetch_page reads
    aiter_raw(), which a buffered httpx.Response(content=...) has already
    consumed in its __init__ (aiter_bytes() alone tolerates that)."""

    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else body.encode()

    async def __aiter__(self):
        yield self.body


class FakeWorld:
    """A scripted model at llm.test plus a few web pages."""

    def __init__(self, replies, pages=None):
        self.replies = list(replies)
        self.pages = pages or {}
        self.llm_requests = []
        self.page_requests = []
        self.page_connections = []

    def handler(self, request):
        if request.url.host == "llm.test":
            self.llm_requests.append(json.loads(request.content))
            reply = self.replies.pop(0)
            if isinstance(reply, int):
                return httpx.Response(reply, text="boom")
            if request.url.path.endswith("/responses"):
                return httpx.Response(200, json=reply)
            message, usage = reply if isinstance(reply, tuple) else (reply, None)
            return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})
        self.page_connections.append(request)
        # Page requests connect to the pinned IP, while Host retains the URL's
        # public name. Reconstruct that URL for the scripted response table.
        page_url = f"{request.url.scheme}://{request.headers['host']}" \
                   f"{request.url.raw_path.decode('ascii')}"
        self.page_requests.append(page_url)
        status, headers, body = self.pages[page_url]
        return httpx.Response(status, headers=headers, stream=_PageBody(body))

    async def run(self, request="как Солярис", cfg=CFG, search=lambda q: ([SOLARIS], False),
                  progress=None, annas=None):
        async def resolve(host):
            return ADDRESSES.get(host) or await real_resolve(host)

        def page_client():
            return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))

        with mock.patch.object(llm_search, "_resolve", resolve), \
                mock.patch.object(llm_search, "_new_page_client", page_client):
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as client:
                return await llm_search.run(request, cfg, client, search, progress,
                                            annas_search=annas)

    def tool_outputs(self):
        return [m["content"] for m in self.llm_requests[-1]["messages"] if m["role"] == "tool"]


real_resolve = llm_search._resolve


class Loop(unittest.IsolatedAsyncioTestCase):
    async def test_only_records_the_model_was_shown_are_returned(self):
        world = FakeWorld([
            call("search_catalog", {"queries": ["солярис"]}),
            call("finish", {"answer": "Вот", "record_ids": [1, 99, 1], "external": [
                {"title": "free", "url": "https://books.test/free"}]}),
        ])
        result = await world.run()
        self.assertEqual(result.answer, "Вот")
        self.assertEqual(result.records, [SOLARIS])  # 99 never shown, 1 only once
        self.assertEqual(result.external, [])  # never opened with fetch_page
        self.assertIn("1 | Лем,Станислав | Солярис |  | sf | ru | fb2", world.tool_outputs()[0])

    async def test_picks_over_the_limit_are_counted_not_lost_silently(self):
        world = FakeWorld([
            call("search_catalog", {"queries": ["a", "b", "c"]}),
            call("finish", {"answer": "ok", "record_ids": [1, 2, 3]}),
        ])
        search = lambda q: ([dict(SOLARIS, inner_book_name=q)], False)  # one distinct file per query
        with mock.patch.object(llm_search, "MAX_PICKS", 2):
            result = await world.run(search=search)
        self.assertEqual((len(result.records), result.dropped), (2, 1))

    async def test_model_is_told_when_a_search_was_cut(self):
        world = FakeWorld([
            call("search_catalog", {"queries": ["кристи"]}),
            call("finish", {"answer": "ok", "record_ids": []}),
        ])
        await world.run(search=lambda q: ([SOLARIS], True))
        self.assertIn('query "кристи": over 1 found, only 1 ranked: add words',
                      world.tool_outputs()[0])

    async def test_a_book_file_keeps_its_id_across_searches(self):
        def search(query):  # a fresh dict per search, like the real one
            return [dict(SOLARIS, inpx_path="a.inpx", container_relpath="c.zip",
                         inner_book_name=f"{query}.fb2" if query == "other" else "1.fb2")], False

        world = FakeWorld([
            call("search_catalog", {"queries": ["солярис", "лем", "other"]}),
            call("finish", {"answer": "ok", "record_ids": [1, 2]}),
        ])
        result = await world.run(search=search)
        self.assertEqual(len(result.records), 2)  # "солярис" and "лем" found one file
        self.assertIn("\n2 | ", world.tool_outputs()[0])

    async def test_external_link_needs_a_fetched_page(self):
        html = "<html><head><title>t</title></head><body><script>x()</script><p>Free  book</p></body></html>"
        world = FakeWorld(
            [
                call("fetch_page", {"url": "https://books.test/free"}),
                call("finish", {"answer": "ok", "record_ids": [], "external": [
                    {"title": "Free", "url": "https://books.test/free"},
                    {"title": "Made up", "url": "https://books.test/other"}]}),
            ],
            pages={"https://books.test/free": (200, {"content-type": "text/html"}, html)},
        )
        result = await world.run()
        self.assertEqual(result.external, [("Free", "https://books.test/free")])
        self.assertEqual(world.tool_outputs(), ["https://books.test/free\n\nFree book"])

    async def test_answer_text_keeps_only_fetched_links(self):
        # The same provenance rule as `external`: Telegram makes plain-text
        # URLs clickable, so an invented link must not ride the answer.
        html = "<html><body><p>Free book</p></body></html>"
        world = FakeWorld(
            [
                call("fetch_page", {"url": "https://books.test/free"}),
                call("finish", {"answer": "Читайте https://books.test/free "
                                          "(или https://phish.test/, или tg://phish/bot)",
                                "record_ids": []}),
            ],
            pages={"https://books.test/free": (200, {"content-type": "text/html"}, html)},
        )
        self.assertEqual((await world.run()).answer,
                         "Читайте https://books.test/free (или , или )")

    async def test_plain_text_reply_keeps_only_fetched_links(self):
        world = FakeWorld([{"content": "См. www.phish.test/x"}])
        self.assertEqual((await world.run()).answer, "См.")

    async def test_external_title_keeps_only_fetched_links(self):
        # Telegram links URLs in the title line too: a fetched url field
        # must not carry an invented link in its title.
        world = FakeWorld(
            [
                call("fetch_page", {"url": "https://books.test/free"}),
                call("finish", {"answer": "ok", "record_ids": [], "external": [
                    {"title": "Free https://phish.test/x", "url": "https://books.test/free"},
                    {"title": "tg://phish/bot", "url": "https://books.test/free"}]}),
            ],
            pages={"https://books.test/free": (200, {"content-type": "text/html"}, "<p>x</p>")},
        )
        self.assertEqual((await world.run()).external,
                         [("Free", "https://books.test/free"),
                          ("https://books.test/free", "https://books.test/free")])

    async def test_tool_calls_past_the_per_turn_cap_are_not_run(self):
        n = llm_search.MAX_TOOL_CALLS_PER_TURN + 3
        calls = [{"id": f"c{i}", "type": "function", "function": {
                     "name": "fetch_page", "arguments": json.dumps({"url": "https://books.test/free"})}}
                 for i in range(n)]
        world = FakeWorld(
            [{"tool_calls": calls}, call("finish", {"answer": "ok", "record_ids": []})],
            pages={"https://books.test/free": (200, {"content-type": "text/html"}, "<p>x</p>")},
        )
        await world.run()
        self.assertEqual(len(world.page_requests), llm_search.MAX_TOOL_CALLS_PER_TURN)
        outputs = world.tool_outputs()
        self.assertEqual(len(outputs), n)  # every call still answered
        self.assertTrue(outputs[-1].startswith("error: only"))

    async def test_oversized_endpoint_answer_is_refused(self):
        with mock.patch.object(llm_search, "LLM_MAX_RESPONSE_BYTES", 1000):
            with self.assertRaises(llm_search.LLMError):
                await FakeWorld([{"content": "x" * 2000}]).run()

    async def test_last_step_must_finish(self):
        cfg = llm_search.Config(**{**CFG.__dict__, "max_steps": 2})
        world = FakeWorld([
            call("search_catalog", {"queries": ["лем"]}),
            call("finish", {"answer": "done", "record_ids": [1]}),
        ])
        result = await world.run(cfg=cfg)
        self.assertEqual([r["tool_choice"] for r in world.llm_requests],
                         ["auto", {"type": "function", "function": {"name": "finish"}}])
        self.assertEqual(result.records, [SOLARIS])

    async def test_broken_tool_arguments_are_reported_to_the_model(self):
        world = FakeWorld([
            call("search_catalog", "not json"),
            call("finish", {"answer": "sorry", "record_ids": []}),
        ])
        result = await world.run()
        self.assertEqual(result.answer, "sorry")
        self.assertTrue(world.tool_outputs()[0].startswith("error:"))

    async def test_booleans_and_strings_are_not_record_ids(self):
        # bool is an int subclass: `true` used to pick record 1.
        world = FakeWorld([
            call("search_catalog", {"queries": ["солярис"]}),
            call("finish", {"answer": "ok", "record_ids": [True, False, "1", 1]}),
        ])
        result = await world.run()
        self.assertEqual(result.records, [SOLARIS])

    async def test_more_queries_than_allowed_are_cut_and_said_so(self):
        queries = [f"q{i}" for i in range(1, llm_search.MAX_QUERIES_PER_CALL + 3)]
        world = FakeWorld([
            call("search_catalog", {"queries": queries}),
            call("finish", {"answer": "ok", "record_ids": [1]}),
        ])
        await world.run()
        output = world.tool_outputs()[0]
        self.assertIn(
            f"note: only the first {llm_search.MAX_QUERIES_PER_CALL} queries were run",
            output,
        )
        self.assertNotIn(f'query "{queries[-1]}"', output)  # the rest were not run

    async def test_arguments_of_the_wrong_shape_are_survived(self):
        searched = []
        world = FakeWorld([
            call("search_catalog", {"queries": "лем солярис"}),
            call("finish", {"answer": "ok", "record_ids": [1],
                            "external": [{"title": "x", "url": ["https://books.test/"]}]}),
        ])
        result = await world.run(search=lambda q: searched.append(q) or ([SOLARIS], False))
        self.assertEqual(searched, ["лем солярис"])  # one query, not one per letter
        self.assertEqual((result.records, result.external), ([SOLARIS], []))

    async def test_unloadable_url_is_reported_to_the_model(self):
        # A host label over 63 characters: the name lookup raises UnicodeError,
        # which is not an httpx.HTTPError.
        world = FakeWorld([
            call("fetch_page", {"url": "https://" + "a" * 70 + ".test/"}),
            call("finish", {"answer": "sorry", "record_ids": []}),
        ])
        result = await world.run()
        self.assertEqual(result.answer, "sorry")
        self.assertTrue(world.tool_outputs()[0].startswith("error: could not load"))

    async def test_plain_text_reply_is_the_answer(self):
        result = await FakeWorld([{"content": " Ничего не нашёл "}]).run()
        self.assertEqual((result.answer, result.records), ("Ничего не нашёл", []))

    async def test_endpoint_error(self):
        with self.assertRaises(llm_search.LLMError):
            await FakeWorld([500]).run()


class ArchiveSearch(unittest.IsolatedAsyncioTestCase):
    """The external-archive tool: same provenance rules as the catalog, and
    the model is never told what the archive is (the endpoint would learn
    the user's choice of source from the system prompt)."""

    ARCHIVE_HIT = {"md5": "0123456789abcdef0123456789abcdef", "source_id": "zlib:1",
                   "title": "Solaris", "author": "Lem,Stanislaw", "year": "1961",
                   "lang": "en", "ext": "epub"}

    async def test_shown_archive_hits_can_be_picked_and_the_source_stays_hidden(self):
        world = FakeWorld([
            call("search_catalog", {"queries": ["солярис"]}),
            call("search_archive", {"queries": ["lem solaris"]}),
            call("finish", {"answer": "ok", "record_ids": [1],
                            "archive_ids": [2, 99]}),
        ])
        result = await world.run(search=lambda q: ([SOLARIS], False),
                                 annas=lambda q: [self.ARCHIVE_HIT])
        self.assertEqual(result.records, [SOLARIS])
        self.assertEqual(result.annas, [self.ARCHIVE_HIT])  # 99 was never shown
        # the model saw the result line, tagged without naming the archive
        # (the catalog search output comes first, the archive's second)
        self.assertIn("2 | Lem,Stanislaw | Solaris | 1961 | en | epub | external archive",
                      world.tool_outputs()[1])
        # and nowhere in what the endpoint receives is the archive named
        self.assertNotRegex(json.dumps(world.llm_requests[0], ensure_ascii=False),
                            r"[Aa]nna")

    def test_hits_show_their_live_seed_count(self):
        line = llm_search.describe_archive_record(
            7, dict(self.ARCHIVE_HIT, seeds=12))
        self.assertIn("| 12 seeds | external archive", line)
        dead = llm_search.describe_archive_record(
            8, dict(self.ARCHIVE_HIT, seeds=0))
        self.assertIn("| no seeds | external archive", dead)
        # no data → no guess, and still no archive name
        self.assertTrue(
            llm_search.describe_archive_record(9, self.ARCHIVE_HIT)
            .endswith("| epub | external archive"))

    async def test_without_the_tool_the_model_gets_no_archive_and_no_prompt(self):
        world = FakeWorld([
            call("search_catalog", {"queries": ["солярис"]}),
            call("finish", {"answer": "ok", "record_ids": [1]}),
        ])
        await world.run()
        payload = json.dumps(world.llm_requests[0], ensure_ascii=False)
        self.assertNotIn("search_archive", payload)  # no tool without the archive
        self.assertNotRegex(payload, r"[Aa]nna")     # and the source stays unnamed

    async def test_namespaces_do_not_leak_into_each_other(self):
        world = FakeWorld([
            call("search_catalog", {"queries": ["солярис"]}),
            call("search_archive", {"queries": ["lem"]}),
            # id 1 is the catalog record, id 2 the archive hit: swapped ids
            call("finish", {"answer": "ok", "record_ids": [2], "archive_ids": [1]}),
        ])
        result = await world.run(search=lambda q: ([SOLARIS], False),
                                 annas=lambda q: [self.ARCHIVE_HIT])
        self.assertEqual((result.records, result.annas), ([], []))

    async def test_picks_are_capped_and_a_failed_search_is_survived(self):
        hits = [dict(self.ARCHIVE_HIT, md5=f"{i:032x}", title=f"t{i}") for i in range(4)]
        world = FakeWorld([
            call("search_archive", {"queries": ["a", "b"]}),
            call("finish", {"answer": "ok", "archive_ids": [1, 2, 3, 4]}),
        ])
        with mock.patch.object(llm_search, "MAX_ARCHIVE_PICKS", 2):
            result = await world.run(search=lambda q: ([], False), annas=lambda q: hits)
        self.assertEqual([h["title"] for h in result.annas], ["t0", "t1"])
        # a search that could not answer reads as no hits, not as an error
        world = FakeWorld([
            call("search_archive", {"queries": ["x"]}),
            call("finish", {"answer": "ok", "archive_ids": []}),
        ])
        result = await world.run(search=lambda q: ([], False), annas=lambda q: None)
        self.assertIn("query \"x\": 0 found", world.tool_outputs()[0])


class UsageAndResponsesApi(unittest.IsolatedAsyncioTestCase):
    async def test_tokens_are_summed_and_priced(self):
        usage = {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 400},
                 "completion_tokens": 100}
        world = FakeWorld([
            (call("search_catalog", {"queries": ["лем"]}), usage),
            (call("finish", {"answer": "ok", "record_ids": [1]}), usage),
        ])
        used = (await world.run()).usage
        self.assertEqual((used.calls, used.input, used.cached, used.output), (2, 2000, 800, 200))
        # 1200 uncached at $1, 800 cached at $0.10, 200 output at $10 per 1M
        self.assertAlmostEqual(used.cost((1.0, 0.10, 10.0)), 0.00328)

    def test_cost_never_goes_negative(self):
        # An endpoint can report more cached than input tokens.
        usage = llm_search.Usage()
        usage.input, usage.cached = 100, 200
        self.assertAlmostEqual(usage.cost((1.0, 0.10, 10.0)), 200 * 0.10 / 1e6)

    async def test_responses_api_keeps_the_conversation_on_the_server(self):
        def response(rid, name, args):
            return {"id": rid, "output": [
                {"type": "reasoning", "summary": []},
                {"type": "function_call", "call_id": f"call-{rid}", "name": name,
                 "arguments": json.dumps(args)}],
                "usage": {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens": 50}}

        cfg = llm_search.Config(**{**CFG.__dict__, "api": "responses", "max_steps": 2,
                                   "reasoning_effort": "low"})
        world = FakeWorld([
            response("r1", "search_catalog", {"queries": ["лем"]}),
            response("r2", "finish", {"answer": "ok", "record_ids": [1]}),
        ])
        result = await world.run(cfg=cfg)
        self.assertEqual(result.records, [SOLARIS])
        self.assertEqual(result.usage.calls, 2)
        first, second = world.llm_requests
        self.assertEqual(first["input"], [{"role": "user", "content": "как Солярис"}])
        self.assertEqual(first["tools"][0]["name"], "search_catalog")  # flat tool format
        self.assertEqual(first["reasoning"], {"effort": "low"})
        self.assertEqual(first["tool_choice"], "auto")
        self.assertNotIn("previous_response_id", first)
        self.assertEqual(second["previous_response_id"], "r1")
        self.assertEqual([i["type"] for i in second["input"]], ["function_call_output"])
        self.assertEqual(second["input"][0]["call_id"], "call-r1")
        self.assertIn("1 | Лем,Станислав | Солярис", second["input"][0]["output"])
        self.assertEqual(second["tool_choice"], {"type": "function", "name": "finish"})
        self.assertEqual(second["instructions"], llm_search.SYSTEM_PROMPT)

    async def test_web_search_results_become_allowed_links(self):
        cfg = llm_search.Config(**{**CFG.__dict__, "api": "responses", "web_search": True})
        searched = {"id": "r1", "output": [
            {"type": "web_search_call", "action": {"type": "search", "query": "solaris free",
                                                   "sources": [{"type": "url", "url": "https://a.test/free"}]}},
            {"type": "function_call", "call_id": "c1", "name": "search_catalog",
             "arguments": json.dumps({"queries": ["лем"]})}]}
        finished = {"id": "r2", "output": [
            {"type": "function_call", "call_id": "c2", "name": "finish", "arguments": json.dumps(
                {"answer": "ok", "record_ids": [1], "external": [
                    {"title": "Free", "url": "https://a.test/free"},
                    {"title": "Invented", "url": "https://b.test/free"}]})}]}
        world = FakeWorld([searched, finished])
        steps = []

        async def progress(text):
            steps.append(text)

        result = await world.run(cfg=cfg, progress=progress)
        self.assertEqual(result.external, [("Free", "https://a.test/free")])
        self.assertEqual(result.usage.web_searches, 1)
        self.assertEqual(steps[0], "🌐 Searching the web: solaris free")
        first = world.llm_requests[0]
        self.assertIn({"type": "web_search"}, first["tools"])
        self.assertEqual(first["include"], ["web_search_call.action.sources"])
        self.assertTrue(first["instructions"].endswith(llm_search.WEB_SEARCH_PROMPT))
        self.assertAlmostEqual(result.usage.cost((0, 0, 0, 10.0)), 0.01)  # $10 per 1000

    async def test_responses_api_plain_text_answer(self):
        cfg = llm_search.Config(**{**CFG.__dict__, "api": "responses"})
        reply = {"id": "r1", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "Ничего"}]}]}
        result = await FakeWorld([reply]).run(cfg=cfg)
        self.assertEqual(result.answer, "Ничего")


class RecordLines(unittest.TestCase):
    def test_withdrawn_books_are_flagged_for_the_model(self):
        self.assertEqual(llm_search.describe_record(3, dict(SOLARIS, withdrawn=True)),
                         "3 | Лем,Станислав | Солярис |  | sf | ru | fb2 | withdrawn")
        self.assertTrue(llm_search.describe_record(3, SOLARIS).endswith("| ru | fb2"))


class PageText(unittest.TestCase):
    def test_body_text_is_kept_when_head_is_not_closed(self):
        # HTML allows leaving out </head>; minified pages do.
        text = llm_search.html_to_text(
            "<html><head><title>T</title><script>x()</script><body><p>Roadside Picnic")
        self.assertIn("Roadside Picnic", text)
        self.assertNotIn("x()", text)


class Ranking(unittest.TestCase):
    def test_the_book_itself_comes_before_namesakes_and_sequels(self):
        def rec(author, title):
            return {"author": author, "title": title}

        records = [rec("Херберт,Брайан:", "Дюна: Дом Атрейдесов"),
                   rec("Херберт,Фрэнк:", "Бог-Император Дюны"),
                   rec("Херберт,Фрэнк:", "Дюна. Мессия Дюны"),
                   rec("Херберт,Фрэнк:", "Дюна")]
        ranked = llm_search.rank_for_query("херберт дюна -брайан", records)
        self.assertEqual([r["title"] for r in ranked],
                         ["Дюна", "Дюна. Мессия Дюны", "Дюна: Дом Атрейдесов", "Бог-Император Дюны"])


class FetchPage(unittest.IsolatedAsyncioTestCase):
    async def fetch(self, url, pages=None, resolver=None):
        world = FakeWorld([], pages or {})

        async def resolve(host):
            return ADDRESSES.get(host) or await real_resolve(host)

        def page_client():
            return httpx.AsyncClient(transport=httpx.MockTransport(world.handler))

        with mock.patch.object(llm_search, "_resolve", resolver or resolve), \
                mock.patch.object(llm_search, "_new_page_client", page_client):
            try:
                return await llm_search.fetch_page(url), world
            except llm_search.PageRefused as e:
                return e, world

    async def test_private_and_odd_urls_are_refused_without_a_request(self):
        for url in ("http://127.0.0.1:8080/", "http://[::1]/", "http://10.1.2.3/",
                    "http://[fe80::1]/", "http://169.254.169.254/latest/meta-data/",
                    "http://localhost/", "http://evil.test/", "http://mixed.test/",
                    "ftp://books.test/", "file:///etc/passwd"):
            result, world = await self.fetch(url)
            self.assertIsInstance(result, llm_search.PageRefused, url)
            self.assertEqual(world.page_requests, [], url)

    async def test_connection_uses_the_single_validated_dns_answer(self):
        answers = iter((["93.184.216.34"], ["10.0.0.5"]))
        resolutions = []

        async def rebind(host):
            resolutions.append(host)
            return next(answers)

        pages = {"https://books.test/free": (200, {"content-type": "text/plain"}, "free")}
        result, world = await self.fetch("https://books.test/free", pages, rebind)
        request = world.page_connections[0]
        self.assertEqual(result, ("https://books.test/free", "free"))
        self.assertEqual(resolutions, ["books.test"])  # no connection-time DNS lookup
        self.assertEqual(request.url.host, "93.184.216.34")
        self.assertEqual(request.headers["host"], "books.test")
        self.assertEqual(request.extensions["sni_hostname"], b"books.test")

    async def test_redirect_into_a_private_network_is_refused(self):
        pages = {"https://books.test/r": (302, {"location": "http://evil.test/admin"}, "")}
        result, world = await self.fetch("https://books.test/r", pages)
        self.assertIsInstance(result, llm_search.PageRefused)
        self.assertEqual(world.page_requests, ["https://books.test/r"])

    async def test_binary_content_is_refused(self):
        pages = {"https://books.test/b.pdf": (200, {"content-type": "application/pdf"}, "%PDF")}
        result, _ = await self.fetch("https://books.test/b.pdf", pages)
        self.assertIsInstance(result, llm_search.PageRefused)

    async def test_gzip_page_is_read(self):
        pages = {"https://books.test/gz": (200, {"content-type": "text/plain",
                                                 "content-encoding": "gzip"},
                                          gzip.compress("Ветер".encode()))}
        result, world = await self.fetch("https://books.test/gz", pages)
        self.assertEqual(result, ("https://books.test/gz", "Ветер"))
        # only what we decode ourselves is advertised
        self.assertEqual(world.page_connections[0].headers["accept-encoding"], "gzip")

    async def test_a_compressed_bomb_decodes_only_up_to_the_cap(self):
        # aiter_bytes() used to hand the whole expansion to the size check as
        # one decoded chunk; here 32 MB of "text", GiBs from a real bomb.
        bomb = gzip.compress(b"A" * (32 << 20), 1)
        pages = {"https://books.test/big": (200, {"content-type": "text/plain",
                                                  "content-encoding": "gzip"}, bomb)}
        with mock.patch.object(llm_search, "PAGE_MAX_BYTES", 64 << 10):
            tracemalloc.start()
            result, _ = await self.fetch("https://books.test/big", pages)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        self.assertEqual(result[1], "A" * llm_search.PAGE_MAX_CHARS)
        self.assertLess(peak, 8 << 20)  # decoding the whole bomb would peak at 32 MB

    async def test_an_encoding_we_did_not_ask_for_is_refused(self):
        pages = {"https://books.test/br": (200, {"content-type": "text/plain",
                                                 "content-encoding": "br"}, b"xxx")}
        result, _ = await self.fetch("https://books.test/br", pages)
        self.assertIsInstance(result, llm_search.PageRefused)


if __name__ == "__main__":
    unittest.main()

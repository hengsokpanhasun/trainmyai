import unittest

from trainmyai.websearch import (
    html_to_text, extract_links, crawl, DuckDuckGoHTML, search_and_read,
)


class FakeFetcher:
    def __init__(self, pages):
        self.pages = pages
        self.fetched = []

    def fetch(self, url):
        self.fetched.append(url)
        if url not in self.pages:
            raise RuntimeError("404")
        return self.pages[url]


PAGES = {
    "https://a.com/": '<html><body><h1>Home</h1><a href="/p1">one</a> <a href="https://b.com/x">ext</a></body></html>',
    "https://a.com/p1": '<html><body>Page one text. <a href="/p2">two</a></body></html>',
    "https://a.com/p2": "<html><body>Page two text.</body></html>",
}


class TestWebSearch(unittest.TestCase):
    def test_html_to_text_strips_tags_and_scripts(self):
        html = "<html><style>x{}</style><p>Hello <b>world</b></p><script>bad()</script></html>"
        self.assertEqual(html_to_text(html), "Hello world")

    def test_extract_links_resolves_relative(self):
        links = extract_links('<a href="/p1">x</a><a href="https://z.com/">z</a>', "https://a.com/")
        self.assertIn("https://a.com/p1", links)
        self.assertIn("https://z.com/", links)

    def test_crawl_respects_domain_and_budget(self):
        f = FakeFetcher(PAGES)
        pages = crawl(["https://a.com/"], f, max_pages=10, max_depth=2, same_domain=True)
        urls = [p["url"] for p in pages]
        self.assertEqual(set(urls), {"https://a.com/", "https://a.com/p1", "https://a.com/p2"})
        self.assertNotIn("https://b.com/x", urls)  # off-domain skipped

    def test_crawl_depth_limit(self):
        f = FakeFetcher(PAGES)
        pages = crawl(["https://a.com/"], f, max_pages=10, max_depth=1, same_domain=True)
        self.assertNotIn("https://a.com/p2", [p["url"] for p in pages])  # depth 2 not reached

    def test_duckduckgo_parse_and_read(self):
        ddg_html = (
            '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fa.com%2Fp1">one</a>'
            '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fa.com%2Fp2">two</a>'
        )
        f = FakeFetcher({**PAGES, DuckDuckGoHTML.ENDPOINT + "plants": ddg_html})
        provider = DuckDuckGoHTML(f)
        self.assertEqual(provider.results("plants", 5),
                         ["https://a.com/p1", "https://a.com/p2"])
        read = search_and_read("plants", provider, f, limit=2)
        self.assertEqual(read[0]["text"], "Page one text. two")


if __name__ == "__main__":
    unittest.main()

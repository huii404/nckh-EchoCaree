"""Unit tests and optional live integration checks for experimental features."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from tests.experiments.demo_app import app as demo_app
from tests.experiments.music_platform import (
    list_local_music,
    list_radio_stations,
    search_itunes_music,
)
from tests.experiments.news_crawler import (
    clean_html_text,
    extract_article_content,
    extract_article_paragraphs,
    fetch_rss_news,
    parse_rss_xml,
)
from tests.experiments.voice_intent import parse_voice_command
from app.voice.intent import parse_voice_command as parse_app_voice_command
from tests.experiments.demo_app import _build_news_speech

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>VnExpress - Tin mới nhất</title>
    <item>
      <title>Thời tiết hôm nay nắng ấm &amp; dễ chịu</title>
      <description>&lt;a href="https://example.com"&gt;&lt;img src="a.jpg"/&gt;&lt;/a&gt;Nhiệt độ trung bình 25 độ C.</description>
      <link>https://vnexpress.net/thoi-tiet-1.html</link>
      <pubDate>Thu, 03 Dec 2026 07:00:00 +0700</pubDate>
    </item>
    <item>
      <title>Khám phá công nghệ hỗ trợ người khiếm thị</title>
      <description>Ứng dụng AI giúp nhận diện đồ vật.</description>
      <link>https://vnexpress.net/cong-nghe-2.html</link>
      <pubDate>Thu, 03 Dec 2026 06:30:00 +0700</pubDate>
    </item>
  </channel>
</rss>
"""


class VoiceIntentTests(unittest.TestCase):
    def test_news_intents(self) -> None:
        res = parse_voice_command("Đọc báo sức khỏe hôm nay")
        self.assertEqual(res.intent, "read_news")
        self.assertEqual(res.category, "suc-khoe")

        next_res = parse_voice_command("Tin tiếp theo")
        self.assertEqual(next_res.intent, "next_news")

    def test_music_and_radio_intents(self) -> None:
        music = parse_voice_command("Mở nhạc Trịnh Công Sơn")
        self.assertEqual(music.intent, "play_music")
        self.assertEqual(music.mode, "music")
        self.assertEqual(music.query, "trinh cong son")

        radio = parse_voice_command("Bật đài VOV3")
        self.assertEqual(radio.intent, "play_music")
        self.assertEqual(radio.mode, "radio")

        polite_music = parse_voice_command("Cho tôi nghe nhạc vàng")
        self.assertEqual(polite_music.intent, "play_music")
        self.assertEqual(polite_music.mode, "music")
        self.assertEqual(polite_music.query, "vang")

        natural_music = parse_voice_command("phát cho tôi một bài nhạc")
        self.assertEqual(natural_music.intent, "play_music")
        self.assertEqual(natural_music.mode, "music")
        self.assertEqual(natural_music.query, "nhac viet")

    def test_stop_care_and_object_fallback(self) -> None:
        self.assertEqual(parse_voice_command("Tắt nhạc").intent, "stop_media")
        self.assertEqual(parse_voice_command("Tắt đài").intent, "stop_media")
        self.assertEqual(parse_voice_command("Dừng đọc báo").intent, "stop_media")
        self.assertEqual(parse_voice_command("Hôm nay uống thuốc gì").intent, "care_reminder")
        obj = parse_voice_command("Tìm giúp tôi cái ghế")
        self.assertEqual(obj.intent, "find_object")

    def test_app_voice_router_separates_camera_news_and_music(self) -> None:
        self.assertEqual(parse_app_voice_command("Tìm giúp tôi cái ghế").intent, "find_object")
        self.assertEqual(parse_app_voice_command("Đọc báo sức khỏe").category, "suc-khoe")
        self.assertEqual(parse_app_voice_command("Mở nhạc Trịnh Công Sơn").query, "trinh cong son")
        self.assertEqual(parse_app_voice_command("Bật đài VOV3").mode, "radio")
        self.assertEqual(parse_app_voice_command("Dừng đọc").intent, "stop_media")
        self.assertEqual(parse_app_voice_command("Đọc chi tiết bài này").intent, "read_full_article")


class NewsCrawlerTests(unittest.TestCase):
    def test_clean_html_and_parse_rss(self) -> None:
        self.assertEqual(clean_html_text("<b>Xin</b> &amp; chào"), "Xin & chào")
        items = parse_rss_xml(SAMPLE_RSS, source="vnexpress", limit=5)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].title, "Thời tiết hôm nay nắng ấm & dễ chịu")
        self.assertEqual(items[0].summary, "Nhiệt độ trung bình 25 độ C.")
        self.assertIn("Thời tiết hôm nay nắng ấm & dễ chịu.", items[0].to_tts_text())

    def test_rss_parser_sorts_newest_first_and_supports_atom_namespaces(self) -> None:
        xml = """<feed xmlns="http://www.w3.org/2005/Atom">
          <entry><title>Tin cũ</title><summary>Tóm tắt cũ</summary><link href="https://vnexpress.net/old"/><updated>2026-12-02T10:00:00+07:00</updated></entry>
          <entry><title>Tin mới</title><summary>Tóm tắt mới</summary><link href="https://vnexpress.net/new"/><updated>2026-12-03T10:00:00+07:00</updated></entry>
        </feed>"""
        items = parse_rss_xml(xml, limit=2)
        self.assertEqual([item.title for item in items], ["Tin mới", "Tin cũ"])
        self.assertEqual(items[0].link, "https://vnexpress.net/new")

    def test_news_speech_announces_source_and_vietnam_publication_time(self) -> None:
        speech = _build_news_speech({"title": "Tin mới", "summary": "Tóm tắt", "source": "vnexpress",
                                     "published_at": "Thu, 03 Dec 2026 07:00:00 +0000"}, "tin-moi", 0)
        self.assertIn("VnExpress", speech)
        self.assertIn("14 giờ 00", speech)
        self.assertIn("Tin mới", speech)

    def test_extract_article_paragraphs(self) -> None:
        sample_html = """
        <html><body>
          <p>Ngắn</p>
          <p>Đây là đoạn nội dung bài báo đủ dài để hệ thống trích xuất và đọc cho người dùng nghe.</p>
          <p>Đoạn thứ hai tiếp tục cung cấp thông tin chi tiết về thời tiết và sức khỏe.</p>
        </body></html>
        """
        paragraphs = extract_article_paragraphs(sample_html)
        self.assertEqual(len(paragraphs), 2)
        self.assertIn("đoạn nội dung bài báo", paragraphs[0])

    def test_article_extraction_reports_truncation(self) -> None:
        html_text = "".join(f"<p>Đoạn nội dung bài báo số {i} đủ dài để được giữ lại trong kết quả.</p>" for i in range(3))
        paragraphs, truncated = extract_article_content(html_text, max_paragraphs=2)
        self.assertEqual(len(paragraphs), 2)
        self.assertTrue(truncated)


class DemoAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(demo_app)

    def test_demo_page_and_radio_and_voice_commands(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Mic Trợ lý", home.text)

        radio = self.client.get("/api/exp/media/radio")
        self.assertEqual(radio.status_code, 200)
        self.assertGreaterEqual(len(radio.json()["items"]), 1)

        cmd_radio = self.client.post("/api/exp/voice/command", json={"text": "Bật đài VOV3"})
        self.assertEqual(cmd_radio.status_code, 200)
        self.assertEqual(cmd_radio.json()["intent"], "play_music")
        self.assertEqual(cmd_radio.json()["mode"], "radio")

        cmd_stop = self.client.post("/api/exp/voice/command", json={"text": "Tắt nhạc"})
        self.assertEqual(cmd_stop.status_code, 200)
        self.assertEqual(cmd_stop.json()["intent"], "stop_media")
        self.assertTrue(cmd_stop.json()["reset"])

    def test_news_cursor_stops_at_end_and_is_per_client(self) -> None:
        from unittest.mock import patch
        sample = [
            {"title": f"Tin {n}", "summary": "Tóm tắt", "link": f"https://vnexpress.net/{n}", "published_at": "", "source": "vnexpress", "tts_text": f"Tin {n}. Tóm tắt"}
            for n in range(2)
        ]
        with patch("tests.experiments.demo_app.get_news", return_value={"items": sample}):
            client_a = TestClient(demo_app)
            client_b = TestClient(demo_app)
            first_a = client_a.post("/api/exp/voice/command", json={"text": "Đọc báo"})
            next_a = client_a.post("/api/exp/voice/command", json={"text": "Tin tiếp theo"})
            end_a = client_a.post("/api/exp/voice/command", json={"text": "Tin tiếp theo"})
            first_b = client_b.post("/api/exp/voice/command", json={"text": "Đọc báo"})
        self.assertEqual(first_a.json()["article"]["title"], "Tin 0")
        self.assertEqual(next_a.json()["article"]["title"], "Tin 1")
        self.assertTrue(end_a.json()["end_of_news"])
        self.assertEqual(first_b.json()["article"]["title"], "Tin 0")

    def test_article_rejects_untrusted_host(self) -> None:
        resp = self.client.get("/api/exp/news/article", params={"url": "https://example.com/story"})
        self.assertEqual(resp.status_code, 422)


class MainVoiceRouteTests(unittest.TestCase):
    def test_voice_router_keeps_camera_search_on_existing_path(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app as main_app
        client = TestClient(main_app)
        with patch("app.main.care_store.authenticate", return_value={"id": 7}), \
             patch("app.main.voice_search", return_value={"target": "ghế"}) as voice_search:
            result = client.post("/api/v1/voice/command", json={"text": "Tìm giúp tôi cái ghế"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["intent"], "find_object")
        voice_search.assert_called_once_with({"target": "ghế"})

    def test_voice_router_returns_music_without_starting_search(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app as main_app
        from tests.experiments.music_platform import MediaTrack
        client = TestClient(main_app)
        with patch("app.main.care_store.authenticate", return_value={"id": 88}), \
             patch("app.main.search_itunes_music", return_value=[MediaTrack("Bài thử 1", "Ca sĩ", "https://media.example/audio1", "itunes_preview"), MediaTrack("Bài thử 2", "Ca sĩ", "https://media.example/audio2", "itunes_preview")]), \
             patch("app.main.voice_search") as voice_search:
            result = client.post("/api/v1/voice/command", json={"text": "Mở nhạc Trịnh"})
            second = client.post("/api/v1/voice/command", json={"text": "Mở nhạc Trịnh"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["intent"], "play_music")
        self.assertEqual(result.json()["track"]["title"], "Bài thử 1")
        self.assertEqual(second.json()["track"]["title"], "Bài thử 2")
        voice_search.assert_not_called()

    def test_voice_router_returns_news_without_starting_search(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app as main_app
        from tests.experiments.news_crawler import NewsItem
        client = TestClient(main_app)
        with patch("app.main.care_store.authenticate", return_value={"id": 9}), \
             patch("app.main._fetch_latest_news", return_value=[NewsItem("Tin thử", "Tóm tắt", "https://vnexpress.net/tin-thu", "Thu, 03 Dec 2026 07:00:00 +0000", "vnexpress")]), \
             patch("app.main.voice_search") as voice_search:
            result = client.post("/api/v1/voice/command", json={"text": "Đọc báo sức khỏe"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["intent"], "read_news")
        self.assertIn("Tin thử", result.json()["speech_text"])
        self.assertIn("14 giờ 00", result.json()["speech_text"])
        voice_search.assert_not_called()

    def test_news_requests_skip_recently_heard_articles_and_rotate_publishers(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app as main_app
        from tests.experiments.news_crawler import NewsItem
        items = [
            NewsItem("Tin mới A", "", "https://vnexpress.net/a", "Thu, 03 Dec 2026 08:00:00 +0000", "vnexpress"),
            NewsItem("Tin mới B", "", "https://dantri.com.vn/b", "Thu, 03 Dec 2026 07:59:00 +0000", "dantri"),
            NewsItem("Tin mới C", "", "https://tuoitre.vn/c", "Thu, 03 Dec 2026 07:58:00 +0000", "tuoitre"),
        ]
        client = TestClient(main_app)
        with patch("app.main.care_store.authenticate", return_value={"id": 55}), \
             patch("app.main._fetch_latest_news", return_value=items):
            first = client.post("/api/v1/voice/command", json={"text": "Đọc báo"}).json()
            second = client.post("/api/v1/voice/command", json={"text": "Đọc báo"}).json()
            third = client.post("/api/v1/voice/command", json={"text": "Đọc báo"}).json()
            exhausted = client.post("/api/v1/voice/command", json={"text": "Đọc báo"}).json()
        titles = [first["article"]["title"], second["article"]["title"], third["article"]["title"]]
        self.assertEqual(len(set(titles)), 3)
        self.assertNotEqual(first["article"]["source"], second["article"]["source"])
        self.assertIsNone(exhausted.get("article"))


class MusicPlatformTests(unittest.TestCase):
    def test_radio_presets_and_local_scan(self) -> None:
        vov3 = list_radio_stations("vov3")
        self.assertEqual(len(vov3), 1)
        self.assertIn("VOV3", vov3[0].title)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nhac_thien.mp3").write_bytes(b"")
            (root / "readme.txt").write_text("ignore", encoding="utf-8")
            tracks = list_local_music(root)
            self.assertEqual(len(tracks), 1)
            self.assertEqual(tracks[0].title, "nhac_thien")
            self.assertEqual(tracks[0].source, "local")


@unittest.skipUnless(os.getenv("ECHOCARE_LIVE_TESTS") == "1", "Set ECHOCARE_LIVE_TESTS=1 to test live RSS/API calls")
class LiveIntegrationTests(unittest.TestCase):
    def test_live_vnexpress_rss(self) -> None:
        items = fetch_rss_news("vnexpress", "tin-moi", limit=2)
        self.assertGreaterEqual(len(items), 1)
        self.assertTrue(items[0].title)

    def test_live_itunes_search(self) -> None:
        tracks = search_itunes_music("Trịnh Công Sơn", limit=2)
        self.assertGreaterEqual(len(tracks), 1)
        self.assertTrue(tracks[0].stream_url.startswith("http"))

    def test_live_vietnamese_tts_endpoint(self) -> None:
        client = TestClient(demo_app)
        resp = client.post("/api/exp/tts", json={"text": "Xin chào, đây là giọng đọc tiếng Việt.", "voice": "female"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "audio/mpeg")
        self.assertGreater(len(resp.content), 1000)

        stream_resp = client.get("/api/exp/tts", params={"text": "Xin chào.", "voice": "male"})
        self.assertEqual(stream_resp.status_code, 200)
        self.assertTrue(stream_resp.headers["content-type"].startswith("audio/mpeg"))
        self.assertGreater(len(stream_resp.content), 1000)


if __name__ == "__main__":
    unittest.main()

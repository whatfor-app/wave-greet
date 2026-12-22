"""Alexa speak(): modern notify.send_message primary, legacy fallback.

Live bug 2026-12-22: calling notify.<device>_announce as a service
returned HTTP 400 — modern notify entities are targets of
notify.send_message, not services themselves.
"""
import io
import unittest
import urllib.error
from unittest import mock

from watcher.ha_client import HAClient, HAError

ENTITY = "notify.kitchen_echo_announce"  # generic example, not a real device
MSG = "Welcome home, friend."


def client_with(fail_services=()):
    client = HAClient("http://127.0.0.1:8123", "test-token")
    calls = []

    def fake_call_service(domain, service, data):
        calls.append((domain, service, data))
        if service in fail_services:
            raise HAError(f"POST /api/services/{domain}/{service} failed: "
                          "HTTP 400 Bad Request: simulated")

    client.call_service = fake_call_service
    return client, calls


class TestSpeak(unittest.TestCase):
    def test_primary_is_send_message_with_entity_id(self):
        client, calls = client_with()
        client.speak(ENTITY, MSG)
        self.assertEqual(calls, [("notify", "send_message",
                                  {"entity_id": ENTITY, "message": MSG})])

    def test_falls_back_to_legacy_announce(self):
        client, calls = client_with(fail_services={"send_message"})
        client.speak(ENTITY, MSG)
        self.assertEqual(calls[1], ("notify", "kitchen_echo_announce",
                                    {"message": MSG,
                                     "data": {"type": "announce"}}))
        self.assertEqual(len(calls), 2)

    def test_falls_back_to_legacy_tts_last(self):
        client, calls = client_with(
            fail_services={"send_message", "kitchen_echo_announce"})
        # announce and tts share the legacy service name, so both fail
        # here only if the fake rejects by service; use a counting fake.
        seen = []

        def flaky(domain, service, data):
            seen.append((domain, service, data))
            if len(seen) < 3:
                raise HAError("simulated 400")

        client.call_service = flaky
        client.speak(ENTITY, MSG)
        self.assertEqual([c[2].get("data", {}).get("type") for c in seen],
                         [None, "announce", "tts"])

    def test_all_fail_raises_with_all_errors(self):
        client, calls = client_with(
            fail_services={"send_message", "kitchen_echo_announce"})
        with self.assertRaises(HAError) as ctx:
            client.speak(ENTITY, MSG)
        self.assertEqual(len(calls), 3)
        self.assertIn("all notify attempts failed", str(ctx.exception))
        self.assertIn("send_message", str(ctx.exception))


class TestErrorBody(unittest.TestCase):
    def test_http_error_includes_response_body_truncated_no_token(self):
        client = HAClient("http://127.0.0.1:8123", "secret-token-value")
        body = ("Service not found. token=secret-token-value " + "x" * 1000)
        err = urllib.error.HTTPError(
            "http://127.0.0.1:8123/api/services/notify/send_message",
            400, "Bad Request", hdrs=None, fp=io.BytesIO(body.encode()))
        with mock.patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(HAError) as ctx:
                client.call_service("notify", "send_message", {"message": MSG})
        text = str(ctx.exception)
        self.assertIn("HTTP 400", text)
        self.assertIn("Service not found", text)
        self.assertNotIn("secret-token-value", text)
        self.assertLess(len(text), 700)


if __name__ == "__main__":
    unittest.main()

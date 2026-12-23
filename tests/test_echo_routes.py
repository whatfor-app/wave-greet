"""Echo command route chain + dual-Echo delayed greeting.

Live failure 2026-12-23 13:25 IST: media_player.play_media
media_content_type=custom -> HTTP 500 "custom is not available as
a music provider" (official Alexa Devices integration; "custom"
is an Alexa Media Player feature). Chain: routine button ->
alexa_devices.send_text_command -> play_media custom.
Also: delayed greeting speaks on main + bedroom alert Echo.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import unittest

from watcher.config import Config, load_config
from watcher.cooldown import Cooldown
from watcher.ha_client import HAClient, HAError
from watcher.main import GreetingAnnouncer
from watcher.show_camera import CameraShow
from tests.test_greeting_delay import FakeClock, FakeGreeter, FakeTimer

PLAYER = "media_player.bedroom_echo_show"
MAIN = "notify.echo_announce"
BEDROOM = "notify.bedroom_echo_announce"


def make_ha(fail_domains=(), device_id="device123", template_error=None):
    ha = HAClient("http://127.0.0.1:8123", "token")
    calls = []
    templates = []

    def call(d, s, data):
        calls.append((d, s, data))
        if d in fail_domains:
            raise HAError(f"HTTP 500 {d} nope")
    ha.call_service = call

    def render(t):
        templates.append(t)
        if template_error:
            raise HAError(template_error)
        return device_id
    ha.render_template = render
    return ha, calls, templates


class TestRouteChain(unittest.TestCase):
    def test_text_command_payload_and_device_resolution(self):
        ha, calls, templates = make_ha()
        route = ha.echo_custom_command(PLAYER, "Show front door")
        self.assertEqual(route, "alexa-devices-text-command")
        self.assertEqual(calls, [("alexa_devices", "send_text_command",
                                  {"device_id": "device123",
                                   "text_command": "Show front door"})])
        self.assertIn(PLAYER, templates[0])

    def test_device_id_cached(self):
        ha, calls, templates = make_ha()
        ha.echo_custom_command(PLAYER, "Show front door")
        ha.echo_custom_command(PLAYER, "Go home")
        self.assertEqual(len(templates), 1)  # resolved once

    def test_device_id_override_skips_template(self):
        ha, calls, templates = make_ha(template_error="HTTP 401 admin")
        route = ha.echo_custom_command(PLAYER, "Show front door",
                                       device_id="override42")
        self.assertEqual(route, "alexa-devices-text-command")
        self.assertEqual(calls[0][2]["device_id"], "override42")
        self.assertEqual(templates, [])

    def test_template_failure_falls_back_to_custom(self):
        ha, calls, _ = make_ha(template_error="HTTP 401 admin required")
        route = ha.echo_custom_command(PLAYER, "Show front door")
        self.assertEqual(route, "alexa-media-player-custom")
        self.assertEqual(calls[-1][0], "media_player")

    def test_text_command_failure_falls_back_and_caches_route(self):
        ha, calls, _ = make_ha(fail_domains={"alexa_devices"})
        self.assertEqual(ha.echo_custom_command(PLAYER, "Show front door"),
                         "alexa-media-player-custom")
        calls.clear()
        ha.echo_custom_command(PLAYER, "Go home")
        # Winning route cached: no re-probe of the failing route.
        self.assertEqual([c[0] for c in calls], ["media_player"])

    def test_routine_button_first(self):
        ha, calls, _ = make_ha()
        route = ha.echo_custom_command(
            PLAYER, "Show front door",
            routine_button="button.account_show_front_door")
        self.assertEqual(route, "routine-button")
        self.assertEqual(calls, [("button", "press",
                                  {"entity_id":
                                   "button.account_show_front_door"})])

    def test_routine_failure_falls_back_to_text(self):
        ha, calls, _ = make_ha(fail_domains={"button"})
        route = ha.echo_custom_command(
            PLAYER, "Show front door",
            routine_button="button.account_show_front_door")
        self.assertEqual(route, "alexa-devices-text-command")
        self.assertEqual([c[0] for c in calls],
                         ["button", "alexa_devices"])

    def test_routine_only_no_player(self):
        ha, calls, _ = make_ha()
        route = ha.echo_custom_command(
            "", "Show front door",
            routine_button="button.account_show_front_door")
        self.assertEqual(route, "routine-button")

    def test_all_routes_fail_raises_with_reasons(self):
        ha, _, _ = make_ha(fail_domains={"button", "alexa_devices",
                                         "media_player"})
        with self.assertRaises(HAError) as ctx:
            ha.echo_custom_command(
                PLAYER, "Show front door",
                routine_button="button.account_show_front_door")
        msg = str(ctx.exception)
        for route in ("routine-button", "alexa-devices-text-command",
                      "alexa-media-player-custom"):
            self.assertIn(route, msg)

    def test_no_route_configured_raises(self):
        ha, _, _ = make_ha()
        with self.assertRaises(HAError):
            ha.echo_custom_command("", "Show front door")

    def test_bad_entity_never_reaches_template(self):
        ha, _, templates = make_ha()
        with self.assertRaises(HAError):
            ha.device_id_for_entity("media_player.x'); evil() #")
        self.assertEqual(templates, [])


class TestRouteConfig(unittest.TestCase):
    def test_env_overrides(self):
        cfg = load_config(path=None, env={
            "WAVE_GREET_SHOW_CAMERA_ROUTINE_BUTTON":
                "button.account_show_front_door",
            "WAVE_GREET_SHOW_HOME_ROUTINE_BUTTON":
                "button.account_go_home",
            "WAVE_GREET_SHOW_CAMERA_DEVICE_ID": "abc123",
            "WAVE_GREET_GREETING_ON_ALERT_ENTITY": "true",
        })
        self.assertEqual(cfg.show_camera_routine_button,
                         "button.account_show_front_door")
        self.assertEqual(cfg.show_home_routine_button,
                         "button.account_go_home")
        self.assertEqual(cfg.show_camera_device_id, "abc123")
        self.assertTrue(cfg.greeting_on_alert_entity)

    def test_greeting_on_alert_defaults_false_opt_in(self):
        self.assertFalse(Config().greeting_on_alert_entity)

    def test_routine_button_validation(self):
        cfg = Config(show_camera_routine_button="switch.not_a_button")
        self.assertTrue(any("show_camera_routine_button" in p
                            for p in cfg.problems()))
        cfg = Config(show_camera_routine_button="button.ok",
                     show_home_routine_button="button.ok_home")
        self.assertFalse(any("routine_button" in p
                             for p in cfg.problems()))

    def test_routine_only_show_enabled(self):
        cfg = Config(dry_run=False,
                     show_camera_routine_button="button.show",
                     show_home_routine_button="button.home")
        ha, calls, _ = make_ha()
        show = CameraShow(cfg, ha, {}, clock=FakeClock(),
                          timer_factory=FakeTimer)
        FakeTimer.instances = []
        self.assertTrue(show.enabled)
        self.assertTrue(show.show_now(reason="wave",
                                      bypass_cooldown=True))
        self.assertEqual(calls[0][0], "button")
        home = [t for t in FakeTimer.instances if t.interval == 15][-1]
        home.fire()
        self.assertEqual(calls[-1], ("button", "press",
                                     {"entity_id": "button.home"}))


class SpeakHA:
    def __init__(self, fail=()):
        self.spoken = []
        self.fail = set(fail)

    def speak(self, entity, message):
        if entity in self.fail:
            raise HAError(f"boom {entity}")
        self.spoken.append((entity, message))


def announcer(ha, alert=BEDROOM, toggle=True, dry_run=False):  # opt-in
    FakeTimer.instances = []
    cfg = Config(dry_run=dry_run, greeting_delay_seconds=25,
                 alexa_notify_entity=MAIN,
                 wave_alert_notify_entity=alert,
                 greeting_on_alert_entity=toggle)
    state = {}
    ann = GreetingAnnouncer(cfg, ha, FakeGreeter(),
                            Cooldown(600, clock=FakeClock()), state,
                            timer_factory=FakeTimer)
    return ann, state


def fire_greeting():
    [t for t in FakeTimer.instances if t.interval == 25][0].fire()


class TestDualGreeting(unittest.TestCase):
    def test_delayed_greeting_on_both_echos(self):
        ha = SpeakHA()
        ann, state = announcer(ha)
        self.assertTrue(ann.wave_detected())
        # Immediate bedroom alert only, before delay.
        self.assertEqual([e for e, _ in ha.spoken], [BEDROOM])
        fire_greeting()
        greeting = ha.spoken[1:]
        self.assertEqual([e for e, _ in greeting], [MAIN, BEDROOM])
        self.assertEqual(greeting[0][1], greeting[1][1])  # same message
        self.assertIsNotNone(state.get("last_greeting"))

    def test_default_off_main_only(self):
        ha = SpeakHA()
        ann, _ = announcer(ha, toggle=False)
        ann.wave_detected()
        fire_greeting()
        self.assertEqual([e for e, _ in ha.spoken], [BEDROOM, MAIN])

    def test_toggle_off_main_only(self):
        ha = SpeakHA()
        ann, _ = announcer(ha, toggle=False)
        ann.wave_detected()
        fire_greeting()
        self.assertEqual([e for e, _ in ha.spoken], [BEDROOM, MAIN])

    def test_no_alert_entity_main_only(self):
        ha = SpeakHA()
        ann, _ = announcer(ha, alert="")
        ann.wave_detected()
        fire_greeting()
        self.assertEqual([e for e, _ in ha.spoken], [MAIN])

    def test_main_failure_bedroom_still_speaks(self):
        ha = SpeakHA(fail={MAIN})
        ann, state = announcer(ha)
        ann.wave_detected()
        fire_greeting()
        self.assertEqual([e for e, _ in ha.spoken], [BEDROOM, BEDROOM])
        self.assertIsNotNone(state.get("last_greeting"))

    def test_bedroom_failure_main_still_speaks(self):
        ha = SpeakHA(fail={BEDROOM})
        ann, state = announcer(ha)
        ann.wave_detected()  # alert fails, isolated
        fire_greeting()
        self.assertEqual([e for e, _ in ha.spoken], [MAIN])
        self.assertIsNotNone(state.get("last_greeting"))

    def test_same_entity_not_spoken_twice(self):
        ha = SpeakHA()
        ann, _ = announcer(ha, alert=MAIN)
        ann.wave_detected()
        fire_greeting()
        # alert + one greeting, no duplicate greeting target
        self.assertEqual([e for e, _ in ha.spoken], [MAIN, MAIN])

    def test_dry_run_speaks_nothing(self):
        ha = SpeakHA()
        ann, state = announcer(ha, dry_run=True)
        ann.wave_detected()
        fire_greeting()
        self.assertEqual(ha.spoken, [])
        self.assertIsNotNone(state.get("last_greeting"))


if __name__ == "__main__":
    unittest.main()

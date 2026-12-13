import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mitmproxy.test import tflow

with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"DATA_DIR": directory}):
    import nest_relay


class OfflineRoutingTest(unittest.TestCase):
    def setUp(self):
        self.patchers = [patch.object(nest_relay, "ALLOW_GOOGLE_UPSTREAM", False),
                         patch.object(nest_relay, "log"),
                         patch.object(nest_relay, "OUTPUT_MODE", "native"),
                         patch.object(nest_relay, "OFFLINE_BOOTSTRAP_ENABLED", False),
                         patch.object(nest_relay, "ASSISTANT_ENABLED", True)]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def hello(self, host, client="192.0.2.10"):
        server = SimpleNamespace(address=None, sni=None)
        data = SimpleNamespace(client_hello=SimpleNamespace(sni=host),
                               context=SimpleNamespace(server=server,
                                                       client=SimpleNamespace(peername=(client, 44321))),
                               ignore_connection=False)
        nest_relay.NestRelay().tls_clienthello(data)
        return data

    def test_assistant_routes_only_to_local_endpoint(self):
        data = self.hello("assistant-s3-pa.googleapis.com")
        self.assertEqual(data.context.server.address, ("127.0.0.1", 18444))
        self.assertTrue(data.ignore_connection)

    def test_media_does_not_bypass_tls_proxy(self):
        data = self.hello("play.googleapis.com")
        self.assertFalse(data.ignore_connection)
        self.assertEqual(data.context.server.address, ("blocked.invalid", 443))

    def request(self, host, path):
        flow = tflow.tflow()
        flow.client_conn.tls = True
        flow.client_conn.sni = host
        flow.request.host = host
        flow.request.path = path
        nest_relay.NestRelay().requestheaders(flow)
        return flow

    def test_google_requests_get_local_failure(self):
        for host, path in [("play.googleapis.com", "/media"),
                           ("clients3.google.com", "/cast/cloudcast/device/register"),
                           ("clients4.google.com", "/uma/v2")]:
            with self.subTest(host=host):
                flow = self.request(host, path)
                self.assertEqual(flow.response.status_code, 503)
                self.assertIn(b"Google upstream disabled", flow.response.content)

    def test_connectivity_probe_is_answered_locally(self):
        for host in ("connectivitycheck.gstatic.com", "clients1.google.com"):
            flow = self.request(host, "/generate_204")
            self.assertEqual(flow.response.status_code, 204)
            self.assertEqual(flow.response.content, b"")

    def test_cast_receiver_and_cached_sdk_are_served_without_upstream(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(nest_relay, "DATA_DIR", directory):
            from pathlib import Path
            sdk = Path(directory) / "cast" / "cast_receiver_framework.js"
            sdk.parent.mkdir()
            sdk.write_bytes(b"cached sdk")
            flow = self.request("www.gstatic.com", "/cast/sdk/default_receiver/1.0/app.html")
            self.assertEqual(flow.response.status_code, 200)
            self.assertIn(b"skipPlayersLoad: true", flow.response.content)
            path = "/cast/sdk/libs/caf_receiver/v3/cast_receiver_framework.js"
            flow = self.request("www.gstatic.com", path)
            self.assertEqual(flow.response.content, b"cached sdk")
            self.assertEqual(flow.response.status_code, 200)
            # Exact routes only: no arbitrary cache files or other hosts.
            self.assertEqual(self.request("other.gstatic.com", path).response.status_code, 503)
            self.assertEqual(self.request("www.gstatic.com", path + "/../secret").response.status_code, 503)
            sdk.unlink()
            flow = self.request("www.gstatic.com", path)
            self.assertEqual(flow.response.status_code, 503)
            self.assertIn(b"setup-cast.sh", flow.response.content)

    def test_bootstrap_is_local_and_uses_nested_credentials(self):
        from app.bootstrap import token_response
        path = "/cast/orchestration/googleoauthtoken"
        self.assertEqual(self.request("clients3.google.com", path).response.status_code, 503)
        body = token_response(['123456789012345678901'])
        with patch.object(nest_relay, "OFFLINE_BOOTSTRAP_ENABLED", True), \
                patch.object(nest_relay, "load_token_response", return_value=body):
            flow = self.request("clients3.google.com", path)
            self.assertEqual(flow.response.status_code, 200)
            self.assertEqual(flow.response.headers["content-type"], "application/x-protobuf")
            self.assertEqual(flow.response.content, body)
            # Enabling local bootstrap never enables a cloud destination.
            self.assertEqual(self.hello("clients3.google.com").context.server.address,
                             ("blocked.invalid", 443))

    def test_missing_local_accounts_fail_closed(self):
        with patch.object(nest_relay, 'OFFLINE_BOOTSTRAP_ENABLED', True), \
                patch.object(nest_relay, 'load_token_response', side_effect=FileNotFoundError):
            flow = self.request('clients3.google.com', '/cast/orchestration/googleoauthtoken')
            self.assertEqual(flow.response.status_code, 503)

    def test_upstream_allowlist_forwards_only_the_listed_path(self):
        token = "/cast/orchestration/googleoauthtoken"
        allow = (("clients3.google.com", token),)
        with patch.object(nest_relay, "UPSTREAM_ALLOW", allow), \
                patch.object(nest_relay, "OFFLINE_BOOTSTRAP_ENABLED", True):
            # Listed host resolves upstream; others stay blocked.
            self.assertEqual(self.hello("clients3.google.com").context.server.address,
                             ("clients3.google.com", 443))
            self.assertEqual(self.hello("play.googleapis.com").context.server.address,
                             ("blocked.invalid", 443))
            self.assertEqual(self.hello("dl.google.com").context.server.address,
                             ("blocked.invalid", 443))
            # Listed path is forwarded (no local response), ahead of local bootstrap.
            flow = self.request("clients3.google.com", token)
            self.assertIsNone(flow.response)
            self.assertEqual(flow.server_conn.address, ("clients3.google.com", 443))
            # Other paths on the same host and other hosts are still refused locally.
            flow = self.request("clients3.google.com", "/cast/cloudcast/device/register")
            self.assertEqual(flow.response.status_code, 503)
            self.assertEqual(self.request("clients4.google.com", token).response.status_code, 503)
        # The S3 endpoint still routes to the local listener, never Google directly.
        with patch.object(nest_relay, "UPSTREAM_ALLOW", allow):
            self.assertEqual(self.hello("assistant-s3-pa.googleapis.com").context.server.address,
                             ("127.0.0.1", 18444))

    def test_stored_base_config_is_served_offline(self):
        path = "/cast/chromecast/device/baseconfig"
        # Without a stored copy the request fails closed, as before.
        self.assertEqual(self.request("clients3.google.com", path).response.status_code, 503)
        with tempfile.TemporaryDirectory() as directory:
            stored = Path(directory) / "cast-baseconfig.bin"
            stored.write_bytes(b"protobuf bytes")
            with patch.object(nest_relay, "CAST_BASECONFIG", stored):
                flow = self.request("clients3.google.com", path + "?m=Nest+Audio")
                self.assertEqual(flow.response.status_code, 200)
                self.assertEqual(flow.response.content, b"protobuf bytes")
                self.assertEqual(flow.response.headers["content-type"], "application/protobuf")
                # Serving it never opens a cloud destination.
                self.assertEqual(self.hello("clients3.google.com").context.server.address,
                                 ("blocked.invalid", 443))
                # Other paths on that host are unaffected.
                self.assertEqual(self.request("clients3.google.com", "/cast/chromecast/device/app")
                                 .response.status_code, 503)

    def test_upstream_allowlist_never_widens_the_firmware_block(self):
        # A careless entry must not become a route to firmware.
        allow = (("dl.google.com", "/"), ("tools.google.com", "/"))
        with patch.object(nest_relay, "UPSTREAM_ALLOW", allow):
            # Blocked host stays refused even though it is allowlisted.
            flow = self.request("dl.google.com", "/anything")
            self.assertEqual(flow.response.status_code, 503)
            # So does a firmware-shaped path on an otherwise allowed host.
            for path in ("/edgedl/x", "/a/update.bin", "/service/update2/x"):
                with self.subTest(path=path):
                    self.assertEqual(self.request("tools.google.com", path).response.status_code, 503)
            # An ordinary path on that host is still forwarded.
            flow = self.request("tools.google.com", "/service/check")
            self.assertIsNone(flow.response)

    def test_upstream_allowlist_parsing(self):
        with patch.dict(os.environ, {"UPSTREAM_ALLOW":
                                     " clients3.google.com/cast/orchestration/googleoauthtoken , Example.com "}):
            import importlib
            module = importlib.reload(nest_relay)
            try:
                self.assertEqual(module.UPSTREAM_ALLOW, (
                    ("clients3.google.com", "/cast/orchestration/googleoauthtoken"),
                    ("example.com", "/")))
            finally:
                with patch.dict(os.environ, {"UPSTREAM_ALLOW": ""}):
                    importlib.reload(nest_relay)

    def test_passthrough_hosts_are_configurable_and_need_upstream(self):
        hosts = ("play.googleapis.com", "homeplatformmesh-pa.googleapis.com")
        with patch.object(nest_relay, "PASSTHROUGH_HOSTS", hosts):
            # Offline mode never tunnels, whatever is listed.
            for host in hosts:
                data = self.hello(host)
                self.assertFalse(data.ignore_connection)
                self.assertEqual(data.context.server.address, ("blocked.invalid", 443))
            # With upstream enabled they are tunnelled undecrypted to Google.
            with patch.object(nest_relay, "ALLOW_GOOGLE_UPSTREAM", True):
                for host in hosts:
                    data = self.hello(host)
                    self.assertTrue(data.ignore_connection)
                    self.assertEqual(data.context.server.address, (host, 443))
                # An unlisted host is still intercepted, not tunnelled.
                data = self.hello("clients3.google.com")
                self.assertFalse(data.ignore_connection)

    def test_passthrough_host_parsing(self):
        with patch.dict(os.environ, {"PASSTHROUGH_HOSTS": " Play.googleapis.com , other.example "}):
            import importlib
            module = importlib.reload(nest_relay)
            try:
                self.assertEqual(module.PASSTHROUGH_HOSTS, ("play.googleapis.com", "other.example"))
            finally:
                with patch.dict(os.environ, {"PASSTHROUGH_HOSTS": ""}):
                    importlib.reload(nest_relay)

    def test_blackholed_hosts_get_no_certificate_and_a_dead_tunnel(self):
        host = "homeplatformmesh-pa.googleapis.com"
        with patch.object(nest_relay, "BLACKHOLE_HOSTS", (host,)), \
                patch.object(nest_relay, "PASSTHROUGH_HOSTS", (host,)), \
                patch.object(nest_relay, "ALLOW_GOOGLE_UPSTREAM", True):
            data = self.hello(host)
            # Refusal wins over passthrough, and never reaches Google.
            self.assertTrue(data.ignore_connection)
            self.assertEqual(data.context.server.address, ("127.0.0.1", 1))
        # The Assistant route still takes precedence over a blackhole entry.
        with patch.object(nest_relay, "BLACKHOLE_HOSTS", ("assistant-s3-pa.googleapis.com",)):
            self.assertEqual(self.hello("assistant-s3-pa.googleapis.com").context.server.address,
                             ("127.0.0.1", 18444))

    def test_passthrough_always_tunnels_without_general_upstream(self):
        hosts = ("play.googleapis.com", "homeplatformmesh-pa.googleapis.com")
        with patch.object(nest_relay, "PASSTHROUGH_HOSTS", hosts), \
                patch.object(nest_relay, "PASSTHROUGH_ALWAYS", True):
            for host in hosts:
                data = self.hello(host)
                self.assertTrue(data.ignore_connection)
                self.assertEqual(data.context.server.address, (host, 443))
            # Only the listed hosts; everything else stays blocked offline.
            data = self.hello("clients3.google.com")
            self.assertFalse(data.ignore_connection)
            self.assertEqual(data.context.server.address, ("blocked.invalid", 443))

    def test_logs_carry_the_client_address(self):
        with patch.object(nest_relay, "log") as log:
            self.hello("connectivitycheck.gstatic.com", client="192.0.2.11")
        self.assertEqual(log.call_args_list[0].kwargs["client"], "192.0.2.11")
        with patch.object(nest_relay, "log") as log:
            self.request("play.googleapis.com", "/media")
        blocked = [c for c in log.call_args_list if c.args and c.args[0] == "upstream_blocked"]
        self.assertTrue(blocked)
        self.assertIn("client", blocked[0].kwargs)

    def test_s3_tunnels_record_which_speaker_owns_them(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(nest_relay, "PEERS", Path(directory)):
            data = SimpleNamespace(
                client=SimpleNamespace(peername=("192.0.2.11", 51000)),
                server=SimpleNamespace(address=("127.0.0.1", 18444), sockname=("127.0.0.1", 49162)))
            nest_relay.NestRelay().server_connected(data)
            self.assertEqual((Path(directory) / "49162").read_text(), "192.0.2.11")
            nest_relay.NestRelay().server_disconnected(data)
            self.assertFalse((Path(directory) / "49162").exists())
            # Other upstream connections are not recorded.
            data.server.address = ("clients3.google.com", 443)
            nest_relay.NestRelay().server_connected(data)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_reverse_proxy_preserves_original_sni_for_local_routing(self):
        flow = tflow.tflow()
        flow.client_conn.tls = True
        flow.client_conn.sni = "connectivitycheck.gstatic.com"
        flow.request.host = "blocked.invalid"
        flow.request.path = "/generate_204"
        nest_relay.NestRelay().requestheaders(flow)
        self.assertEqual(flow.response.status_code, 204)
        self.assertEqual(flow.request.host, "connectivitycheck.gstatic.com")


if __name__ == "__main__":
    unittest.main()

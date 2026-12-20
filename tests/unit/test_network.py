from ipaddress import IPv4Network
from unittest import TestCase
from unittest.mock import patch

from momo_tts.management.network import console_address


class ConsoleNetworkTest(TestCase):
    def test_explicit_interface_and_local_mode(self):
        address = str(IPv4Network("192.168.0.0/30")[2])
        self.assertEqual(console_address(address), address)
        self.assertEqual(console_address("loopback"), "")
        for invalid in ("0.0.0.0", "198.51.100.7", "localhost", "100.64.1.1", "127.0.0.1", "169.254.1.2"):
            with self.assertRaises(ValueError):
                console_address(invalid)

    @patch("momo_tts.management.network.socket.socket")
    def test_auto_uses_private_default_route_only(self, socket):
        probe = socket.return_value.__enter__.return_value
        address = str(IPv4Network("172.16.0.0/30")[2])
        for host, expected in ((address, address), ("203.0.113.2", "")):
            probe.getsockname.return_value = (host, 24000)
            self.assertEqual(console_address("auto"), expected)
        probe.connect.side_effect = OSError("offline")
        self.assertEqual(console_address("auto"), "")

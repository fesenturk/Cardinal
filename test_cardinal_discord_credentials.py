import os
import tempfile
import unittest
from unittest.mock import patch

from cardinal_discord_transport import (
    DiscordTransportFactory,
    ManagerTunnel,
    _windows_protect,
)


@unittest.skipUnless(os.name == "nt", "Windows user credential storage")
class DiscordCredentialTests(unittest.TestCase):
    def test_personal_identity_rejected_and_verified_bot_saved_atomically(self):
        candidate = "synthetic-test-token-only-123456"
        with tempfile.TemporaryDirectory() as folder:
            factory = DiscordTransportFactory(ManagerTunnel(folder, folder))
            with patch.object(factory, "_client") as get_client:
                client = get_client.return_value
                client.request.return_value = {"id": "42", "username": "Member"}
                with self.assertRaisesRegex(ValueError, "bot token"):
                    factory.save_token(candidate)
                self.assertFalse(factory.protected_file.exists())
                client.request.return_value = {
                    "id": "43",
                    "username": "Resident",
                    "bot": True,
                }
                factory.save_token(candidate)
                ciphertext = factory.protected_file.read_bytes()
                self.assertNotIn(candidate.encode(), ciphertext)
                self.assertFalse(factory.token_file.exists())
                self.assertEqual(
                    _windows_protect(ciphertext, decrypt=True).decode(), candidate
                )
                factory()
                get_client.assert_called_with(candidate)
                client.request.return_value = {"bot": False}
                with self.assertRaises(ValueError):
                    factory.save_token("another-synthetic-test-token")
                self.assertEqual(factory.protected_file.read_bytes(), ciphertext)
                self.assertEqual(client.close.call_count, 3)


if __name__ == "__main__":
    unittest.main()

import threading
import unittest
from unittest.mock import Mock

from cardinal_discord_commands import (
    CommandSession,
    HISTORY_PERMISSIONS,
    MESSAGE_COMMAND,
    invocation,
    register_command,
)
from cardinal_discord_transport import DiscordHTTPError


def command(**extra):
    row = {
        "id": "123",
        "type": 2,
        "application_id": "90",
        "token": "synthetic-private-token",
        "channel_id": "12",
        "guild_id": "3",
        "data": {
            "name": "cardinal",
            "type": 1,
            "options": [
                {"name": "message", "type": 3, "value": "How do rainbows form?"}
            ],
        },
        "member": {"user": {"id": "65", "username": "Visitor"}},
        "context": 0,
        "authorizing_integration_owners": {"0": "3", "1": "65"},
        "app_permissions": str((1 << 11) | (1 << 15)),
    }
    return {**row, **extra}


class CommandTests(unittest.TestCase):
    def test_register_preserves_guild_defaults_and_other_commands_and_is_idempotent(
        self,
    ):
        guild = {
            "oauth2_install_params": {
                "scopes": ["bot", "applications.commands"],
                "permissions": "101376",
            }
        }
        app = {"id": "90", "integration_types_config": {"0": guild}}
        commands = [
            {"id": "78", "application_id": "90", "name": "different", "type": 1}
        ]

        def api_request(method, path, body=None):
            if path == "/applications/@me":
                if method == "PATCH":
                    app.update(body)
                return app
            self.assertEqual(path, "/applications/90/commands")
            if method == "POST":
                commands.append({**body, "application_id": "90", "id": "45"})
                return commands[-1]
            return commands

        api = Mock()
        api.request.side_effect = api_request
        result = register_command(api, enable_install=True)
        self.assertEqual(commands[-1]["contexts"], [0, 1, 2])
        self.assertEqual(commands[-1]["integration_types"], [0, 1])
        self.assertEqual(
            (commands[-2]["name"], commands[-2]["type"]), (MESSAGE_COMMAND, 3)
        )
        self.assertNotIn("options", commands[-2])
        self.assertEqual(
            [opt["name"] for opt in commands[-1]["options"]],
            ["message", "share", "search", "context"],
        )
        self.assertEqual(
            result["options"], [opt["name"] for opt in commands[-1]["options"]]
        )
        self.assertEqual(commands[-1]["options"][1]["type"], 5)
        self.assertFalse(commands[-1]["options"][1]["required"])
        self.assertEqual(app["integration_types_config"]["0"], guild)
        self.assertEqual(result["id"], "45")
        self.assertTrue(result["user_install"] and result["registered"])
        api.reset_mock()
        self.assertEqual(register_command(api, enable_install=True), result)
        self.assertEqual(
            [c.args[0] for c in api.request.call_args_list], ["GET", "GET"]
        )
        self.assertFalse(result["message_content_allowed"])
        for grant in (1 << 18, 1 << 19):
            app["flags"] = grant
            self.assertTrue(
                register_command(api, enable_install=False)["message_content_allowed"]
            )

    def test_guild_install_checks_actual_thread_permission(self):
        self.assertFalse(invocation(command(), "90")["ephemeral"])
        self.assertTrue(invocation(command(channel={"type": 11}), "90")["ephemeral"])
        self.assertFalse(
            invocation(
                command(channel={"type": 11}, app_permissions=str(1 << 38)), "90"
            )["ephemeral"]
        )
        self.assertIsNone(invocation(command(), "12"))
        self.assertIsNone(invocation(command(token="../bad"), "90"))
        self.assertIsNone(invocation(command(data={"name": "other", "type": 1}), "90"))

    def test_personal_install_defaults_to_the_current_dm_or_group(self):
        for context, channel_type in ((1, 1), (2, 1), (2, 3)):
            with self.subTest(context=context, channel_type=channel_type):
                row = command(
                    context=context,
                    channel={"type": channel_type},
                    authorizing_integration_owners={"1": "65"},
                )
                row.pop("guild_id")
                row["user"] = row.pop("member")["user"]
                self.assertFalse(invocation(row, "90")["ephemeral"])

    def test_personal_install_default_in_server_uses_member_external_apps_permission(
        self,
    ):
        for permissions, ephemeral in (
            (1 << 50, False),
            (8, False),
            (0, True),
            (1 << 11, True),
            (None, False),
        ):
            with self.subTest(permissions=permissions):
                row = command(authorizing_integration_owners={"1": "65"})
                if permissions is not None:
                    row["member"]["permissions"] = str(permissions)
                self.assertEqual(invocation(row, "90")["ephemeral"], ephemeral)

    def test_share_overrides_personal_and_server_defaults_only_for_this_interaction(
        self,
    ):
        for user_install, guild, permissions, share, ephemeral in (
            (False, "3", 0, False, True),
            (True, "3", 1 << 50, True, False),
            (True, "3", 8, True, False),
            (True, "3", 1 << 11, True, True),
            (True, "", 0, True, False),
            (True, "", 0, False, True),
        ):
            with self.subTest(
                user_install=user_install,
                guild=guild,
                permissions=permissions,
                share=share,
            ):
                row = command(guild_id=guild, context=0 if guild else 2)
                if user_install:
                    row["authorizing_integration_owners"] = {"1": "65"}
                row["member"]["permissions"] = str(permissions)
                row["data"]["options"].insert(
                    0, {"name": "share", "type": 5, "value": share}
                )
                self.assertEqual(invocation(row, "90")["ephemeral"], ephemeral)
        row["data"]["options"][0]["value"] = "false"
        self.assertIsNone(invocation(row, "90"))

    def test_explicit_private_ack_is_kept_in_a_server_that_allows_public_replies(self):
        session = CommandSession(
            Mock(), "90", threading.Event(), Mock(), Mock(), False, Mock()
        )
        row = command(authorizing_integration_owners={"1": "65"})
        row["member"]["permissions"] = str(1 << 50)
        row["data"]["options"].append({"name": "share", "type": 5, "value": False})
        session.submit(row)
        session.ack(session.acks.get_nowait())
        session.api.request.assert_called_once_with(
            "POST",
            "/interactions/123/synthetic-private-token/callback",
            {"type": 5, "data": {"flags": 64}},
        )
        self.assertTrue(session.turns.get_nowait()["ephemeral"])

    def test_public_callback_denial_falls_back_to_private_before_running_model(self):
        from cardinal_discord_transport import DiscordHTTPError

        api, speak = Mock(), Mock()
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        session.submit(command(authorizing_integration_owners={"1": "65"}))
        job = session.acks.get_nowait()
        api.request.side_effect = [DiscordHTTPError(403), None]
        session.ack(job)
        self.assertEqual(
            [c.args[2] for c in api.request.call_args_list],
            [{"type": 5}, {"type": 5, "data": {"flags": 64}}],
        )
        self.assertTrue(session.turns.get_nowait()["ephemeral"])
        speak.assert_not_called()

    def test_default_personal_reply_deferred_publicly_and_attached_to_original_interaction(
        self,
    ):
        calls = []
        api = Mock()
        api.request.side_effect = lambda *a, **k: calls.append((a, k))
        synth = Mock(return_value=("Local response", {"step": 5}))
        image = Mock(return_value=b"picture")
        status = Mock()
        commands = CommandSession(
            api, "90", threading.Event(), synth, image, True, status
        )
        original = command(authorizing_integration_owners={"1": "65"})
        commands.submit(original)
        commands.submit(original)
        self.assertEqual(commands.acks.qsize(), 1)
        job = commands.acks.get_nowait()
        commands.ack(job)
        synth.assert_not_called()
        self.assertEqual(
            calls[0][0],
            ("POST", "/interactions/123/synthetic-private-token/callback", {"type": 5}),
        )
        commands.answer(commands.turns.get_nowait())
        self.assertTrue(synth.call_args.args[0]["direct"])
        self.assertNotIn(original["token"], repr(synth.call_args))
        self.assertNotIn(original["token"], repr(status.call_args_list))
        image.assert_called_once_with({"step": 5}, True)
        self.assertEqual(
            calls[1],
            (
                (
                    "PATCH",
                    "/webhooks/90/synthetic-private-token/messages/@original",
                    {"content": "Local response"},
                ),
                {"synapse_png": b"picture"},
            ),
        )
        self.assertEqual(len(calls), 2)

    def test_summon_without_file_access_shows_turn_axes_but_remembers_only_speech(self):
        from cardinal_motor_output import motor_output

        trace = {"neuro_step": 14, "motor_output": motor_output(14, 0.2, -0.3, 0.4)}
        api, record = Mock(), Mock()

        def request(method, path, body=None, **options):
            if method == "PATCH":
                return {
                    "channel_id": "12",
                    "id": "352",
                    "author": {"id": "90"},
                    "content": body["content"],
                }

        api.request.side_effect = request
        session = CommandSession(
            api,
            "90",
            threading.Event(),
            Mock(return_value=("Maybe a paper kite.", trace)),
            Mock(return_value=None),
            True,
            Mock(),
            record,
        )
        session.submit(command(app_permissions=str(1 << 11)))
        session.ack(session.acks.get_nowait())
        session.answer(session.turns.get_nowait())
        self.assertIn("Y -0.300", api.request.call_args.args[2]["content"])
        self.assertEqual(record.call_args.args[0]["motor_output"]["step"], 14)
        _, turns, _ = next(iter(session.conversations.values()))
        self.assertEqual(turns[-1]["text"], "Maybe a paper kite.")

    def test_expired_and_cancelled_interactions_do_not_start_inference(self):
        session = CommandSession(
            Mock(), "90", threading.Event(), Mock(), Mock(), False, Mock()
        )
        session.submit(command())
        job = session.acks.get_nowait()
        job["received"] -= 4
        session.ack(job)
        session.api.request.assert_not_called()
        session.cancel.set()
        session.answer(job)
        session.speak.assert_not_called()

    def test_only_confirmed_non_ephemeral_response_can_receive_a_public_receipt(self):
        record = Mock()
        api = Mock()
        response = {
            "id": "1111",
            "channel_id": "12",
            "content": "Here.",
            "author": {"id": "90"},
            "flags": 0,
        }
        api.request.return_value = response
        speak = Mock(return_value=("Here.", {"step": 1}))
        session = CommandSession(
            api,
            "90",
            threading.Event(),
            speak,
            Mock(return_value=None),
            False,
            Mock(),
            record,
        )
        session.submit(command())
        job = session.acks.get_nowait()
        session.answer(job)
        record.assert_called_once()
        self.assertNotIn(job["token"], repr(record.call_args))
        self.assertNotIn(job["text"], repr(record.call_args))
        record.reset_mock()
        session.answer({**job, "ephemeral": True})
        session.answer({**job, "guild": "", "ephemeral": False})
        response["flags"] = 64
        session.answer(job)
        record.assert_not_called()

    def test_slash_reads_the_summoning_thread_and_retrieves_relevant_earlier_messages(
        self,
    ):
        app_perms = HISTORY_PERMISSIONS | (1 << 38)
        row = command(
            channel={"type": 11, "parent_id": "98"}, app_permissions=str(app_perms)
        )
        row["member"]["permissions"] = str(HISTORY_PERMISSIONS)
        row["data"]["options"][0]["value"] = "Which prism did we use?"

        def message(n, text, **extra):
            return {
                "id": str(n),
                "channel_id": "12",
                "author": {"id": "61"},
                "content": text,
                **extra,
            }

        sample = [message(n, "a later discussion") for n in range(11, 111)]
        sample[2] = message(13, "We used a quartz prism")
        sample[-4:] = [
            message(107, "foreign", channel_id="98"),
            message(108, "private", flags=64),
            message(109, "different guild", guild_id="66"),
            message(124, "in the future"),
        ]
        api = Mock()
        api.request.side_effect = [sample, None]
        speak = Mock(return_value=("Quartz.", {}))
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        session.submit(row)
        session.answer(session.acks.get_nowait())
        self.assertEqual(
            api.request.call_args_list[0].args,
            ("GET", "/channels/12/messages?limit=100&before=123"),
        )
        lines = [m["text"] for m in speak.call_args.args[0]["messages"]]
        self.assertIn("We used a quartz prism", lines)
        self.assertEqual(lines[-1], "Which prism did we use?")
        self.assertTrue(
            set(lines).isdisjoint(
                ["foreign", "private", "different guild", "in the future"]
            )
        )
        row["member"]["permissions"] = str(1 << 10)
        self.assertFalse(invocation(row, "90")["can_read"])
        row["app_permissions"] = str(1 << 10)
        row["member"]["permissions"] = "8"
        self.assertFalse(invocation(row, "90")["can_read"])

    def test_private_channel_selected_post_is_read_with_no_history_grant(self):
        row = command(
            guild_id="",
            context=2,
            channel={"type": 3},
            authorizing_integration_owners={"1": "65"},
        )
        selected = {
            "id": "29",
            "channel_id": "12",
            "author": {"id": "44", "username": "Alex"},
            "content": "My sketch of Saturn",
            "attachments": [{"filename": "rings.png"}],
        }
        row["data"] = {
            "type": 3,
            "name": MESSAGE_COMMAND,
            "target_id": "29",
            "resolved": {"messages": {"29": selected}},
        }
        session = CommandSession(
            Mock(),
            "90",
            threading.Event(),
            Mock(return_value=("Great rings.", {})),
            Mock(),
            False,
            Mock(),
        )
        session.submit(row)
        job = session.acks.get_nowait()
        self.assertFalse(job["can_read"])
        session.answer(job)
        session.api.request.assert_called_once()
        payload = session.speak.call_args.args[0]
        self.assertEqual(payload["selected_message_id"], "29")
        self.assertEqual([m["author_id"] for m in payload["messages"]], ["44", "65"])
        self.assertIn("rings.png", payload["messages"][0]["text"])
        selected["flags"] = 64
        self.assertTrue(invocation(row, "90")["ephemeral"])
        selected["channel_id"] = "80"
        self.assertIsNone(invocation(row, "90"))

    def test_self_contained_spread_request_keeps_priority_on_both_install_types(self):
        prompt = "so death 4 of cups and the world for my future"
        for on_server in (False, True):
            with self.subTest(on_server=on_server):
                row = command(
                    app_permissions="8",
                    member={"permissions": "8", "user": {"id": "65"}},
                    authorizing_integration_owners={"0": "3", "1": "65"}
                    if on_server
                    else {"1": "65"},
                )
                row["data"]["options"][0]["value"] = prompt
                api, report = Mock(), Mock()
                api.request.side_effect = (
                    [
                        [
                            {
                                "id": "111",
                                "author": {"id": "18"},
                                "channel_id": "12",
                                "content": "nice to meet you too fren",
                            }
                        ],
                        None,
                    ]
                    if on_server
                    else [None]
                )
                speak = Mock(
                    return_value=("Your three cards suggest a transition.", {})
                )
                commands = CommandSession(
                    api,
                    "90",
                    threading.Event(),
                    speak,
                    Mock(),
                    False,
                    Mock(),
                    report_context=report,
                )
                commands.submit(row)
                commands.answer(commands.acks.get_nowait())
                payload = speak.call_args.args[0]
                self.assertEqual(payload["addressed_message_id"], row["id"])
                self.assertEqual(payload["messages"][-1]["text"], prompt)
                expected = {
                    "status": "available" if on_server else "unavailable",
                    "readable": int(on_server),
                    "source": "history" if on_server else "none",
                }
                self.assertEqual(payload["channel_context"], expected)
                report.assert_called_once_with(expected)
                self.assertEqual(
                    [c.args[0] for c in api.request.call_args_list],
                    ["GET", "PATCH"] if on_server else ["PATCH"],
                )

    def test_user_install_can_read_through_bot_membership_only_where_both_have_channel_access(
        self,
    ):
        prompt = "so death 4 of cups and the world for my future"
        for member, actor_perms, denied, read in (
            (True, HISTORY_PERMISSIONS, False, True),
            (False, HISTORY_PERMISSIONS, False, False),
            (True, 1 << 10, False, False),
            (True, HISTORY_PERMISSIONS, True, False),
        ):
            with self.subTest(member=member, actor_perms=actor_perms, denied=denied):
                row = command(
                    authorizing_integration_owners={"1": "65"},
                    app_permissions=str(1 << 15),
                    member={"permissions": str(actor_perms), "user": {"id": "65"}},
                )
                row["data"]["options"][0]["value"] = prompt
                api, membership, speak = (
                    Mock(),
                    Mock(return_value=member),
                    Mock(return_value=("Here.", {})),
                )
                probe = member and actor_perms == HISTORY_PERMISSIONS
                room = [
                    {
                        "id": "111",
                        "author": {"id": "18"},
                        "channel_id": "12",
                        "content": "We were talking about cards.",
                    }
                ]
                api.request.side_effect = (
                    [DiscordHTTPError(403) if denied else room] if probe else []
                ) + [None]
                commands = CommandSession(
                    api,
                    "90",
                    threading.Event(),
                    speak,
                    Mock(),
                    False,
                    Mock(),
                    bot_guild_member=membership,
                )
                commands.submit(row)
                commands.answer(commands.acks.get_nowait())
                payload = speak.call_args.args[0]
                self.assertEqual(payload["messages"][-1]["text"], prompt)
                self.assertEqual(payload["channel_context"]["readable"], int(read))
                self.assertEqual(
                    payload["channel_context"]["status"],
                    "available" if read else "unavailable",
                )
                self.assertEqual(
                    [c.args[0] for c in api.request.call_args_list],
                    ["GET", "PATCH"] if probe else ["PATCH"],
                )
                if actor_perms == HISTORY_PERMISSIONS:
                    membership.assert_called_once_with("3")
                else:
                    membership.assert_not_called()

    def test_lookup_with_no_channel_text_explains_actual_status_and_how_to_share_a_post(
        self,
    ):
        for access, status, reason in (
            (False, "unavailable", "access"),
            (True, "empty", "no earlier messages"),
        ):
            for prompt in ("what did harpo just say?", "Read the last channel message"):
                with self.subTest(access=access, prompt=prompt):
                    row = command(
                        app_permissions="8",
                        member={"permissions": "8", "user": {"id": "65"}},
                        authorizing_integration_owners={"0": "3"}
                        if access
                        else {"1": "65"},
                    )
                    row["data"]["options"][0]["value"] = prompt
                    api, speak, report = Mock(), Mock(), Mock()
                    api.request.side_effect = [[], None] if access else [None]
                    session = CommandSession(
                        api,
                        "90",
                        threading.Event(),
                        speak,
                        Mock(),
                        False,
                        Mock(),
                        report_context=report,
                    )
                    session.submit(row)
                    session.answer(session.acks.get_nowait())
                    report.assert_called_once_with(
                        {"status": status, "source": "none", "readable": 0}
                    )
                    speak.assert_not_called()
                    text = api.request.call_args.args[2]["content"]
                    self.assertIn(reason, text)
                    self.assertIn("Apps → Ask Cardinal", text)
                    self.assertIn("/cardinal context", text)

    def test_channel_lookup_does_not_intercept_other_tasks_or_supplied_conversation(
        self,
    ):
        for prompt, pasted in (
            ("What did the cards say for my future?", ""),
            ("Read the last channel message and interpret my spread", ""),
            ("What did harpo just say?", "Harpo wrote: see you tomorrow"),
        ):
            with self.subTest(prompt=prompt):
                row = command(authorizing_integration_owners={"1": "65"})
                row["data"]["options"][0]["value"] = prompt
                if pasted:
                    row["data"]["options"].append(
                        {"name": "context", "type": 3, "value": pasted}
                    )
                api, speak = Mock(), Mock(return_value=("Response", {}))
                session = CommandSession(
                    api, "90", threading.Event(), speak, Mock(), False, Mock()
                )
                session.submit(row)
                session.answer(session.acks.get_nowait())
                self.assertEqual(
                    speak.call_args.args[0]["messages"][-1]["text"], prompt
                )

        api, speak = Mock(), Mock(return_value=("The Moon.", {}))
        api.request.return_value = {
            "id": "130",
            "channel_id": "12",
            "author": {"id": "90"},
            "content": "The Moon.",
        }
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        first = command(authorizing_integration_owners={"1": "65"})
        session.submit(first)
        session.answer(session.acks.get_nowait())
        for interaction, prompt, use_memory in (
            ("150", "What did I just say?", True),
            ("160", "What did you just say?", True),
            ("170", "What did harpo just say?", False),
        ):
            follow = command(id=interaction, authorizing_integration_owners={"1": "65"})
            follow["data"]["options"][0]["value"] = prompt
            speak.reset_mock()
            session.submit(follow)
            session.answer(session.acks.get_nowait())
            self.assertEqual(speak.called, use_memory)
            if use_memory:
                self.assertIn(
                    "The Moon.",
                    [r["text"] for r in speak.call_args.args[0]["messages"][:-1]],
                )

    def test_lookup_by_speaker_retains_their_latest_post_outside_the_ten_message_window(
        self,
    ):
        posts = [
            {
                "id": str(i),
                "channel_id": "12",
                "author": {"id": "58", "username": "Other"},
                "content": "harpo just left",
            }
            for i in range(82, 115)
        ]
        for i in (0, 4):
            posts[i].update(
                author={"id": "42", "username": "harpo", "global_name": "Forest Elf"},
                member={"nick": "Moss"},
                content="Let's meet by the station.",
            )
        for name in ("Harpo", "Moss", "<@42>"):
            row = command(
                app_permissions="8", member={"permissions": "8", "user": {"id": "65"}}
            )
            row["data"]["options"][0]["value"] = f"what did {name} just say?"
            api, speak = Mock(), Mock(return_value=("The station.", {}))
            api.request.side_effect = [list(reversed(posts)), None]
            session = CommandSession(
                api, "90", threading.Event(), speak, Mock(), False, Mock()
            )
            session.submit(row)
            session.answer(session.acks.get_nowait())
            payload = speak.call_args.args[0]
            self.assertEqual(payload["selected_message_id"], "86")
            self.assertIn("86", [m["id"] for m in payload["messages"][:-1]])

    def test_explicit_source_survives_followup_for_its_own_invoker_and_visibility(self):
        for source in ("selected", "pasted"):
            with self.subTest(source=source):
                row = command(authorizing_integration_owners={"1": "65"})
                excerpt = "My cards are the Moon and the Sun."
                if source == "selected":
                    msg = {
                        "id": "100",
                        "channel_id": "12",
                        "author": {"id": "77", "username": "Sam"},
                        "content": excerpt,
                    }
                    row["data"] = {
                        "type": 3,
                        "name": MESSAGE_COMMAND,
                        "target_id": "100",
                        "resolved": {"messages": {"100": msg}},
                    }
                else:
                    row["data"]["options"].append(
                        {"name": "context", "type": 3, "value": excerpt}
                    )
                api, speak = Mock(), Mock(return_value=("About your cards.", {}))
                api.request.return_value = {
                    "id": "133",
                    "channel_id": "12",
                    "author": {"id": "90"},
                    "content": "About your cards.",
                }
                session = CommandSession(
                    api, "90", threading.Event(), speak, Mock(), False, Mock()
                )
                session.submit(row)
                session.answer(session.acks.get_nowait())
                payload = speak.call_args.args[0]
                self.assertEqual(
                    payload["channel_context"],
                    {"status": "unavailable", "readable": 0, "source": source},
                )
                self.assertEqual(payload["messages"][-2]["text"], excerpt)
                follow = command(id="144", authorizing_integration_owners={"1": "65"})
                follow["data"]["options"][0]["value"] = (
                    "Interpret both cards for my future."
                )
                session.submit(follow)
                session.answer(session.acks.get_nowait())
                again = speak.call_args.args[0]
                self.assertEqual(
                    again["selected_message_id"], payload["selected_message_id"]
                )
                self.assertEqual(
                    again["channel_context"]["source"], "previous_selection"
                )
                self.assertIn(excerpt, [r["text"] for r in again["messages"]])
                self.assertEqual(
                    again["messages"][-1]["text"], follow["data"]["options"][0]["value"]
                )
                for different in (
                    {"ephemeral": True},
                    {"channel": "50"},
                    {"user": "77"},
                ):
                    job = {**invocation(follow, "90"), **different}
                    self.assertNotIn(
                        excerpt, [r["text"] for r in session._dialogue(job)]
                    )
                self.assertTrue(
                    all(c.args[0] == "PATCH" for c in api.request.call_args_list)
                )

    def test_history_metadata_distinguishes_hidden_content_and_partial_access(self):
        row = command(
            app_permissions="8", member={"permissions": "8", "user": {"id": "65"}}
        )
        hidden = {
            "id": "72",
            "channel_id": "12",
            "author": {"id": "89"},
            "content": "",
            "attachments": [],
        }
        own = {
            "id": "73",
            "channel_id": "12",
            "author": {"id": "90"},
            "content": "I'm Cardinal.",
        }
        for batch, status, count in (
            ([], "empty", 0),
            ([hidden], "redacted", 0),
            ([hidden, own], "partial", 1),
        ):
            api, speak = Mock(), Mock(return_value=("Okay.", {}))
            api.request.side_effect = [batch, None]
            session = CommandSession(
                api, "90", threading.Event(), speak, Mock(), False, Mock()
            )
            session.submit(row)
            session.answer(session.acks.get_nowait())
            payload = speak.call_args.args[0]
            self.assertEqual(payload["channel_context"]["status"], status)
            self.assertEqual(payload["channel_context"]["readable"], count)
            self.assertNotIn("", [r["text"] for r in payload["messages"]])

    def test_authorized_rich_post_supplies_its_actual_text_and_metadata_without_downloading_files(
        self,
    ):
        api, speak = Mock(), Mock(return_value=("Choose jade.", {}))
        api.request.side_effect = [
            [
                {
                    "id": "42",
                    "channel_id": "12",
                    "author": {"id": "17", "bot": True},
                    "embeds": [
                        {"title": "Voting starts now", "description": "Choose a gem"}
                    ],
                    "poll": {
                        "question": {"text": "Which gemstone?"},
                        "answers": [{"poll_media": {"text": "Jade"}}],
                    },
                    "attachments": [
                        {
                            "filename": "gems.png",
                            "description": "Four gems",
                            "url": "https://example.org/file.png",
                        }
                    ],
                }
            ],
            None,
        ]
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        session.submit(
            command(
                app_permissions="8", member={"permissions": "8", "user": {"id": "65"}}
            )
        )
        session.answer(session.acks.get_nowait())
        context = speak.call_args.args[0]["messages"][0]["text"]
        for phrase in (
            "Voting starts now",
            "Choose a gem",
            "Which gemstone?",
            "Jade",
            "gems.png",
            "Four gems",
        ):
            self.assertIn(phrase, context)
        self.assertNotIn("https://", context)
        self.assertEqual(
            [c.args[0] for c in api.request.call_args_list], ["GET", "PATCH"]
        )

    def test_older_question_pages_back_and_prioritizes_material_earlier_than_the_latest_hundred(
        self,
    ):
        row = command(
            id="1000",
            app_permissions="8",
            member={"permissions": "8", "user": {"id": "65"}},
        )
        row["data"]["options"][0]["value"] = "Which prism did the group choose earlier?"
        first = [
            {
                "id": str(n),
                "channel_id": "12",
                "author": {"id": "42"},
                "content": "Filler",
            }
            for n in range(800, 900)
        ]
        match = {
            "id": "22",
            "author": {"id": "54"},
            "channel_id": "12",
            "content": "We chose the Delphi prism.",
        }
        api, speak = Mock(), Mock(return_value=("Delphi.", {}))
        api.request.side_effect = [first, [match], None]
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        session.submit(row)
        session.answer(session.acks.get_nowait())
        self.assertEqual(
            api.request.call_args_list[1].args,
            ("GET", "/channels/12/messages?limit=100&before=800"),
        )
        payload = speak.call_args.args[0]
        self.assertEqual(payload["selected_message_id"], "22")
        self.assertTrue(
            any(m["text"] == "We chose the Delphi prism." for m in payload["messages"])
        )
        session.submit({**row, "id": "1001"})
        api.request.side_effect = [first, DiscordHTTPError(403), None]
        session.answer(session.acks.get_nowait())
        self.assertEqual(len(speak.call_args.args[0]["messages"]), 1)

    def test_search_uses_channel_scoped_index_and_never_includes_another_room(self):
        row = command(
            id="1000",
            app_permissions="8",
            member={"permissions": "8", "user": {"id": "65"}},
        )
        row["data"]["options"].append(
            {"name": "search", "type": 3, "value": "lost prism"}
        )
        first = [
            {
                "id": str(n),
                "channel_id": "12",
                "author": {"id": "42"},
                "content": "Filler",
            }
            for n in range(800, 900)
        ]
        hit = {
            "id": "44",
            "author": {"id": "22"},
            "channel_id": "12",
            "content": "I found that lost prism.",
        }
        api, speak = Mock(), Mock(return_value=("It was found.", {}))
        api.request.side_effect = [
            first,
            {
                "messages": [
                    [hit],
                    [{**hit, "id": "40", "channel_id": "13", "content": "wrong room"}],
                ]
            },
            None,
        ]
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        session.submit(row)
        session.answer(session.acks.get_nowait())
        self.assertEqual(
            api.request.call_args_list[1].args,
            (
                "GET",
                "/guilds/3/messages/search?channel_id=12&max_id=800&limit=10&content=lost%20prism",
            ),
        )
        texts = [m["text"] for m in speak.call_args.args[0]["messages"]]
        self.assertIn(hit["content"], texts)
        self.assertNotIn("wrong room", texts)
        # The index can reject the app even when actual channel history is readable.
        session.submit({**row, "id": "1001"})
        api.request.side_effect = [first, DiscordHTTPError(403), [hit], None]
        session.answer(session.acks.get_nowait())
        result = speak.call_args.args[0]
        self.assertEqual(result["selected_message_id"], hit["id"])
        self.assertEqual(result["channel_context"]["status"], "available")

    def test_history_rate_limit_never_blocks_command_acknowledgement_or_model_fallback(
        self,
    ):
        row = command(
            app_permissions="8", member={"permissions": "8", "user": {"id": "65"}}
        )
        api, speak = Mock(), Mock(return_value=("Answer.", {}))
        api.request.side_effect = [DiscordHTTPError(429, retry_after=30), None, None]
        session = CommandSession(
            api, "90", threading.Event(), speak, Mock(), False, Mock()
        )
        for ident in ("124", "125"):
            session.submit({**row, "id": ident})
            session.answer(session.acks.get_nowait())
        self.assertEqual(
            [c.args[0] for c in api.request.call_args_list], ["GET", "PATCH", "PATCH"]
        )
        self.assertEqual(speak.call_count, 2)

    def test_unavailable_history_still_answers_and_memory_respects_privacy_audience_and_expiry(
        self,
    ):
        row = command(
            guild_id="",
            context=1,
            channel={"type": 1},
            authorizing_integration_owners={"1": "65"},
        )
        row["data"]["options"].append({"name": "share", "type": 5, "value": False})
        api = Mock()
        post = {
            "id": "124",
            "channel_id": "12",
            "content": "Private answer",
            "author": {"id": "90"},
            "flags": 64,
        }
        api.request.side_effect = [DiscordHTTPError(403), post]
        session = CommandSession(
            api,
            "90",
            threading.Event(),
            Mock(return_value=("Private answer", {})),
            Mock(),
            False,
            Mock(),
        )
        session.submit(row)
        job = session.acks.get_nowait()
        self.assertTrue(job["can_read"])
        session.answer(job)
        followup = {**job, "interaction": "160", "text": "Why?", "can_read": False}
        self.assertEqual(
            [r["text"] for r in session._dialogue(followup)],
            ["How do rainbows form?", "Private answer", "Why?"],
        )
        for different in (
            {"channel": "13"},
            {"user": "70"},
            {"guild": "42"},
            {"ephemeral": False},
        ):
            self.assertEqual(len(session._dialogue({**followup, **different})), 1)
        from unittest.mock import patch

        with patch(
            "cardinal_discord_commands.time.monotonic", return_value=float("inf")
        ):
            self.assertEqual(len(session._dialogue(followup)), 1)

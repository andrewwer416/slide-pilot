"""Exercise the standalone admin schema and its migration of saved WebUI valves."""

import asyncio
import itertools
import unittest

from pydantic import ValidationError

import package_model

OLD_FLAGS = ("HIGH_CONNECTOR_CHECK", "LINK_EVIDENCE_ONLY", "EXTRA_EVIDENCE_TOOLS")
MODES = ["Auto", "Strict", "Standard"]


def exported_pipe(**package):
    module = {"__name__": "standalone"}
    exec(
        compile(package_model.function_code(**package), "standalone.py", "exec"), module
    )
    return module["Pipe"]


class EvidenceModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = exported_pipe(data_id="slides_data")

    def test_schema_and_default(self):
        for api in (
            self.pipe,
            exported_pipe(folder_id="slides"),
            exported_pipe(data="old"),
        ):
            with self.subTest(api=api):
                schema = api.Valves.model_json_schema()["properties"]
                self.assertTrue(set(OLD_FLAGS).isdisjoint(schema))
                self.assertEqual(schema["EVIDENCE_MODE"]["enum"], MODES)
                self.assertEqual(schema["EVIDENCE_MODE"]["default"], "Auto")
                self.assertEqual(api.Valves().EVIDENCE_MODE, "Auto")
                self.assertEqual(list(api.UserValves.model_fields), ["EFFORT"])
                self.assertEqual(api.UserValves().EFFORT, "High")

    def test_saved_flags_normalize_once_and_preserve_other_settings(self):
        for check, strict, tools in itertools.product((False, True), repeat=3):
            flags = dict(zip(OLD_FLAGS, (check, strict, tools), strict=True))
            expected = "Strict" if strict else ("Auto" if check else "Standard")
            for data in (flags, {k: str(v).lower() for k, v in flags.items()}):
                with self.subTest(data=data):
                    config = dict(
                        **data,
                        HIGH_DETAIL_RETRIES=0,
                        VISION_MAX_TOKENS=4096,
                        RENDER_TOKEN="PRIVATE",
                        ALLOWED_USERS="admin",
                    )
                    original = config.copy()
                    valves = self.pipe.Valves.model_validate(config)
                    self.assertEqual(valves.EVIDENCE_MODE, expected)
                    self.assertEqual(config, original)
                    saved = valves.model_dump()
                    self.assertTrue(set(OLD_FLAGS).isdisjoint(saved))
                    self.assertEqual(saved["HIGH_DETAIL_RETRIES"], 0)
                    self.assertEqual(saved["VISION_MAX_TOKENS"], 4096)
                    self.assertEqual(saved["RENDER_TOKEN"], "PRIVATE")
                    self.assertEqual(saved["ALLOWED_USERS"], "admin")
                    self.assertEqual(self.pipe.Valves(**saved), valves)

    def test_partial_and_conflicting_settings(self):
        valves = self.pipe.Valves
        self.assertEqual(valves(LINK_EVIDENCE_ONLY="yes").EVIDENCE_MODE, "Strict")
        self.assertEqual(valves(HIGH_CONNECTOR_CHECK="0").EVIDENCE_MODE, "Standard")
        self.assertEqual(valves(EXTRA_EVIDENCE_TOOLS=True).EVIDENCE_MODE, "Auto")
        for mode in MODES:
            saved = valves(
                EVIDENCE_MODE=mode, LINK_EVIDENCE_ONLY=True, HIGH_CONNECTOR_CHECK=False
            )
            self.assertEqual(saved.EVIDENCE_MODE, mode)
        with self.assertRaises(ValidationError):
            valves(EVIDENCE_MODE="invalid", LINK_EVIDENCE_ONLY=True)
        with self.assertRaises(ValidationError):
            valves(LINK_EVIDENCE_ONLY="invalid")

    def test_admin_diagnostic_reports_effective_policy_only(self):
        pilot = self.pipe()
        pilot.valves = pilot.Valves(
            ALLOWED_USERS="ok", LINK_EVIDENCE_ONLY=True, RENDER_TOKEN="PRIVATE"
        )
        body = {"messages": [{"role": "user", "content": "Check vision settings"}]}
        user = {"id": "ok", "role": "user", "valves": {"EVIDENCE_MODE": "Auto"}}
        self.assertIn("Access denied", asyncio.run(pilot.pipe(body, user)))
        report = asyncio.run(pilot.pipe(body, dict(user, role="admin")))
        self.assertIn("EVIDENCE_MODE=Strict", report)
        for key in (*OLD_FLAGS, "PRIVATE"):
            self.assertNotIn(key, report)

    def test_admin_form_matches_library_type_and_preserves_old_limits(self):
        for folder, api in (
            (False, self.pipe),
            (True, exported_pipe(folder_id="slides")),
        ):
            schema = api.Valves.model_json_schema()["properties"]
            # The folder reader exposes its first-attempt budget and the
            # existing High timeout. Keep the other installation unchanged.
            self.assertLessEqual(len(schema), 18 if folder else 15)
            self.assertEqual("MATCH_INITIAL_TOKENS" in schema, folder)
            self.assertEqual("HIGH_TIMEOUT_SECONDS" in schema, folder)
            self.assertEqual("MATCH_PROTOCOL" in schema, folder)
            self.assertEqual("MATCH_READER" in schema, folder)
            self.assertEqual("LIBRARY_DIR" in schema, folder)
            self.assertNotIn("RERANK_IMAGES", schema)
            self.assertIn("RENDER_URL", schema)
            if not folder:
                self.assertEqual(schema["RENDER_TOKEN"]["input"]["type"], "password")
            saved = api.Valves(
                HIGH_FULL_PAGE_FIRST=False,
                HIGH_TIMEOUT_SECONDS=234,
                HIGH_DETAIL_IMAGE_MIB=1.5,
                RERANK_TIMEOUT_SECONDS=12,
            )
            self.assertNotIn("HIGH_FULL_PAGE_FIRST", schema)
            restored = api.Valves(**saved.model_dump())
            self.assertFalse(restored.HIGH_FULL_PAGE_FIRST)
            self.assertEqual(
                (
                    restored.HIGH_TIMEOUT_SECONDS,
                    restored.HIGH_DETAIL_IMAGE_MIB,
                    restored.RERANK_TIMEOUT_SECONDS,
                ),
                (234, 1.5, 12),
            )

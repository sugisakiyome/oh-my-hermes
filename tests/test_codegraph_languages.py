"""#4185: stdlib TypeScript/JavaScript extraction behind the language registry."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from _cli_harness import run_cli
from omh.codegraph import build_codegraph
from omh.codegraph import scanner as scanner_module
from omh.codegraph.languages import (
    LANGUAGE_REGISTRY,
    extract_typescript,
    language_for_path,
    module_name_for_script_path,
    resolve_script_import,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


SOURCE = """\
import React from "react";
import { useState, useEffect as ue } from './hooks';
import * as ns from "../shared/utils";
import type { Foo } from "./types";
import "./global.css";
export * from "./reexport";
export { alpha, beta as gamma } from "./named";
const dyn = await import("./lazy");
const req = require("./legacy");
export interface Props { name: string }
export type Alias = string;
export enum Color { Red }
export class Widget {
  render() {}
}
export default function createWidget(props: Props): Widget {}
const arrow = (x: number) => x + 1;
export const asyncArrow = async (x: number) => x;
const fnExpr = function () { return 1; };
async function* gen() {}
"""


class TypescriptExtractionTests(unittest.TestCase):
    def test_imports_cover_default_named_namespace_side_effect_require_and_export_from(self) -> None:
        imports, _ = extract_typescript(SOURCE, "src/app/widget.tsx")
        triples = {(item["kind"], item["module"], item.get("name")) for item in imports}
        self.assertIn(("import", "react", None), triples)
        self.assertIn(("from_import", "./hooks", "useState"), triples)
        self.assertIn(("from_import", "./hooks", "useEffect"), triples)
        self.assertIn(("import", "../shared/utils", None), triples)
        self.assertIn(("from_import", "./types", "Foo"), triples)
        self.assertIn(("import", "./global.css", None), triples)
        self.assertIn(("from_import", "./reexport", "*"), triples)
        self.assertIn(("from_import", "./named", "alpha"), triples)
        self.assertIn(("from_import", "./named", "beta"), triples)
        self.assertIn(("import", "./lazy", None), triples)
        self.assertIn(("import", "./legacy", None), triples)
        aliases = {(item["module"], item.get("name"), item.get("alias")) for item in imports if item.get("alias")}
        self.assertIn(("react", None, "React"), aliases)
        self.assertIn(("./hooks", "useEffect", "ue"), aliases)
        self.assertIn(("../shared/utils", None, "ns"), aliases)
        self.assertIn(("./named", "beta", "gamma"), aliases)
        self.assertTrue(all(item["line"] >= 1 for item in imports))

    def test_symbols_cover_declarations_at_top_level_only(self) -> None:
        _, symbols = extract_typescript(SOURCE, "src/app/widget.tsx")
        by_name = {symbol["name"]: symbol for symbol in symbols}
        self.assertEqual(by_name["Props"]["kind"], "interface")
        self.assertEqual(by_name["Alias"]["kind"], "type")
        self.assertEqual(by_name["Color"]["kind"], "enum")
        self.assertEqual(by_name["Widget"]["kind"], "class")
        self.assertEqual(by_name["createWidget"]["kind"], "function")
        self.assertEqual(by_name["arrow"]["kind"], "function")
        self.assertEqual(by_name["asyncArrow"]["kind"], "function")
        self.assertEqual(by_name["fnExpr"]["kind"], "function")
        self.assertEqual(by_name["gen"]["kind"], "function")
        self.assertEqual(by_name["Widget"]["qualified_name"], "src.app.widget.Widget")
        # `render` is indented inside the class body: not a top-level symbol.
        self.assertNotIn("render", by_name)

    def test_registry_and_path_helpers(self) -> None:
        self.assertEqual(language_for_path("a.ts"), "typescript")
        self.assertEqual(language_for_path("a.JSX"), "javascript")
        self.assertIsNone(language_for_path("a.py"))
        self.assertIn(".tsx", LANGUAGE_REGISTRY)
        self.assertEqual(module_name_for_script_path("src/lib/store.ts"), "src.lib.store")
        self.assertEqual(module_name_for_script_path("src/lib/index.ts"), "src.lib")
        scanned = {"src/lib/store.ts", "src/lib/index.tsx", "src/app.tsx"}
        self.assertEqual(resolve_script_import("src/app.tsx", "./lib/store", scanned), ["src/lib/store.ts"])
        self.assertEqual(resolve_script_import("src/app.tsx", "./lib/store.ts", scanned), ["src/lib/store.ts"])
        self.assertEqual(resolve_script_import("src/app.tsx", "./lib", scanned), ["src/lib/index.tsx"])
        self.assertEqual(resolve_script_import("src/app.tsx", "react", scanned), [])
        self.assertEqual(resolve_script_import("src/app.tsx", "../../outside", scanned), [])


class TypescriptGraphTests(unittest.TestCase):
    def test_graph_records_script_files_and_relative_internal_edges(self) -> None:
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write(repo / "src" / "lib" / "store.ts", "export function persist(v: number) {\n  return v;\n}\n")
            _write(
                repo / "src" / "app.tsx",
                'import { persist } from "./lib/store";\nimport React from "react";\n'
                "export const App = () => persist(1);\n",
            )
            _write(repo / "tool.py", "def ok():\n    return True\n")

            graph = build_codegraph(repo, generated_at="2026-01-01T00:00:00Z")

        self.assertEqual(graph["stats"]["file_count"], 3)
        self.assertEqual(graph["stats"]["python_file_count"], 1)
        self.assertEqual(graph["stats"]["script_file_count"], 2)
        self.assertIn(
            ("src/app.tsx", "src/lib/store.ts", "imports_internal"),
            {(edge["from"], edge["to"], edge["kind"]) for edge in graph["edges"]},
        )
        symbols = {symbol["qualified_name"]: symbol for symbol in graph["symbols"]}
        self.assertEqual(symbols["src.lib.store.persist"]["kind"], "function")
        self.assertEqual(symbols["src.app.App"]["path"], "src/app.tsx")
        kinds = {record["path"]: record["kind"] for record in graph["files"]}
        self.assertEqual(kinds["src/lib/store.ts"], "typescript")
        self.assertEqual(kinds["tool.py"], "python")

    def test_summary_text_names_both_languages(self) -> None:
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write(repo / "src" / "lib" / "store.ts", "export function persist(v: number) {\n  return v;\n}\n")
            _write(repo / "tool.py", "def ok():\n    return True\n")
            status, stdout, stderr = run_cli(
                ["codegraph", "summary", "--repo", str(repo)], output_json=False
            )

        self.assertEqual(status, 0, stderr)
        self.assertIn("2 (1 Python, 1 TypeScript/JavaScript)", stdout)

    def test_script_cache_hit_skips_the_extractor(self) -> None:
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write(repo / "src" / "lib" / "store.ts", "export function persist(v: number) {\n  return v;\n}\n")
            first = build_codegraph(repo, generated_at="2026-01-01T00:00:00Z")
            with patch.object(scanner_module, "_scan_script_file", side_effect=AssertionError("cache miss")):
                second = build_codegraph(repo, generated_at="2026-01-01T00:00:00Z")

        self.assertEqual(first, second)

    def test_later_imports_and_later_hunks_still_match_in_same_file(self) -> None:
        source = (
            "export function first() {\n  return 1;\n}\n\n"
            'export async function second() {\n  const m = await import("./late");\n  return m;\n}\n'
        )
        imports, symbols = extract_typescript(source, "src/late.ts")
        self.assertEqual([item["module"] for item in imports], ["./late"])
        self.assertEqual([symbol["name"] for symbol in symbols], ["first", "second"])


if __name__ == "__main__":
    unittest.main()

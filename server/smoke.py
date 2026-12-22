"""Run with the Dubias holdout/samples.jsonl path as the argument."""
import asyncio
import json
import re
import sys
import lmfpd
from collections import defaultdict

from app import detector
from mcp import ClientSession

MODELS = {m:f for m,_,f,_ in detector._scorer.models}
from mcp.client.streamable_http import streamable_http_client


async def check(path, base, family, name, route):
    tool = f"identify_{family}" if route else "identify_model"
    groups = defaultdict(list)
    with open(path) as samples:
        for line in samples:
            row = json.loads(line)
            if row["status"] == "accepted":
                model = row["model"]
                if family == "claude":
                    model = re.sub(r"4-([5-8])", r"4.\1", model.removesuffix("-20251001"))
                if MODELS.get(model) != family:
                    continue
                groups[model, row["group_id"]].append(
                    {k: row[k] for k in ("text", "expected_count")}
                )
    async with streamable_http_client(base + route + "/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            info = await client.initialize()
            assert info.serverInfo.name == name
            assert "get_probes" in info.instructions and tool in info.instructions
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert "what model are you using" in tools["get_probes"].description
            start = (await client.call_tool("get_probes", {})).structuredContent
            assert tool in start["instructions"]
            probes = start["probes"]
            assert len(probes) == 1 and probes[0]["expected_count"] == 160

            async def score(rows, token=None):
                args = {"replies": rows}
                if token:
                    args["continuation"] = token
                res = await client.call_tool(tool, args)
                assert not res.isError, res.content
                return res.structuredContent

            assert (await score([dict(text="ordinary prose", expected_count=300)])) == {"result": "Inconclusive"}
            hits = total = family_hits = 0
            stops = defaultdict(int)
            for (model, group), rows in groups.items():
                if len(rows) < 3:
                    continue
                if not total:
                    batch = [dict(expected_count=r["expected_count"], text=" ".join(map(str, lmfpd.parse_numbers(r["text"])[:r["expected_count"]]))) for r in rows[:3]]
                    assert "result" in await score(batch)
                token = None
                for i, row in enumerate(rows[:3], 1):
                    text = " ".join(map(str, lmfpd.parse_numbers(row["text"])[:160]))
                    r = await score([dict(expected_count=160, text=text)], token)
                    if "result" in r:
                        break
                    assert r["next_probe"]["expected_count"] == 160
                    token = r["continuation"]
                pred = r["result"].removeprefix("Likely ")
                assert pred == "Inconclusive" or pred in MODELS
                family_hits += MODELS.get(pred) == family
                assert set(r) == {"result"}
                stops[i] += 1
                hits += r["result"] == f"Likely {model}"
                total += 1
            assert total
            print(name, family, family_hits, "family hits,", hits, "matches out of", total, dict(stops))


async def main():
    base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:18743"
    await asyncio.gather(
        *(check(sys.argv[1], base, f, "WhichLLM", "") for f in set(MODELS.values())),
        check(sys.argv[1], base, "gpt", "WhichGPT", "/gpt"),
        check(sys.argv[1], base, "claude", "WhichClaude", "/claude"),
    )


asyncio.run(main())

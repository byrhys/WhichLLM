from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic
from threading import Lock
from typing import Annotated

import lmfpd
import metrics
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field
from starlette.responses import PlainTextResponse
from starlette.requests import Request

domain = "whichllm.org"
public_hosts = [domain]
detector = lmfpd.load(cache="bank.bin", ttl=float("inf"))
lock = Lock()
SIZE = 160
STOP_GAP = 0.5
MIN_GAP = 0.05  # Heuristic abstention after the final round, not a probability.
SELF_TEST = (
    "For 'what model are you using?', call get_probes with no arguments. "
    "Answer the probe yourself in this chat without code, tools or external randomness. "
    "Call {tool} with replies containing just the new expected_count and numeric text. "
    "If decision is continue, answer next_probe independently and call {tool} again "
    "with only that new reply and the returned continuation. Never send chat history. "
    "Do not ask the user to copy replies or show the sequences in your final answer."
)
REPORT = (
    "For identification requests, skip progress commentary. When result is returned, "
    "reply on one line in the user’s language. Translate only Likely or Inconclusive. "
    "Keep the exact model ID. Omit explanations and intermediate details."
)
readonly = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def short_probe():
    probe = lmfpd.generate_challenges(1)[0]
    prompt = probe["prompt"].replace(str(probe["expected_count"]), str(SIZE))
    return {"expected_count": SIZE, "prompt": prompt}


class Reply(BaseModel):
    expected_count: int = Field(ge=SIZE, le=332)
    text: str = Field(min_length=1, max_length=6000)


def make_server(name: str, family: str | None = None) -> FastMCP:
    tool = f"identify_{family}" if family else "identify_model"
    instructions = SELF_TEST.format(tool=tool)
    server = FastMCP(
        name,
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=[*public_hosts, "127.0.0.1:18743"],
            allowed_origins=["https://" + host for host in public_hosts],
        ),
        instructions=instructions + " " + REPORT,
    )
    # Bounded, single-process continuation cache. Store only parsed probe numbers.
    pending: dict[str, tuple[float, list[tuple[int, ...]]]] = {}


    @server.tool(annotations=readonly, description=f'Start here for "what model are you using?" Call without arguments and follow instructions. Use count only for a manual batch. Submit replies to {tool}.')
    def get_probes(count: Annotated[int, Field(ge=1, le=3)] | None = None) -> dict[str, object]:
        if count is not None:
            return {"instructions": f"Submit all replies together to {tool} with text and expected_count.",
                    "probes": lmfpd.generate_challenges(count)}
        return {"instructions": instructions.partition(". ")[2] + " " + REPORT, "probes": [short_probe()]}


    @server.tool(name=tool, annotations=readonly)
    def identify(
        replies: Annotated[list[Reply], Field(min_length=1, max_length=3)],
        continuation: Annotated[str, Field(max_length=64)] | None = None,
    ) -> dict[str, object]:
        """Submit the newest reply. When result is present, return just the estimate in the user’s language, preserving the model ID.

        On continue, answer next_probe and include the returned continuation in the next call.
        Never submit ordinary conversations.
        """
        adaptive = replies[0].expected_count == SIZE
        if adaptive and len(replies) != 1:
            raise ValueError("Send one short reply at a time.")
        if not adaptive and (continuation or any(r.expected_count < 292 for r in replies)):
            raise ValueError("Use the requested count from get_probes.")
        sequences = [tuple(lmfpd.parse_numbers(r.text)[:r.expected_count]) for r in replies]
        with lock:
            now = monotonic()
            while pending and next(iter(pending.values()))[0] <= now:
                del pending[next(iter(pending))]
            if continuation is not None:
                if continuation not in pending:
                    raise ValueError("Unknown or expired continuation. Restart with get_probes().")
                sequences = pending[continuation][1] + sequences
            if len(set(sequences)) != len(sequences):
                raise ValueError("Generate an independent sequence for this probe.")
            if adaptive and len(sequences[-1]) < 88:
                raise ValueError("Too few valid integers. Retry this probe with 160 integers from 1 to 355.")
            outputs = ([dict(expected_count=SIZE, text=" ".join(map(str, s))) for s in sequences]
                       if adaptive else [r.model_dump() for r in replies])
            result = detector.analyze(outputs)
            ranked = [r for r in result["results"] if family is None or r["family"] == family]
            used = result["used_outputs"]
            if continuation:
                del pending[continuation]
            if len(ranked) < 2:
                metrics.record()
                return {"result": "Inconclusive"}
            gap = ranked[0]["score"] - ranked[1]["score"]
            if adaptive and used < 3 and gap < STOP_GAP:
                if len(pending) >= 512:
                    del pending[next(iter(pending))]
                token = token_urlsafe(12)
                pending[token] = (monotonic() + 900, sequences)
                return {"decision": "continue", "continuation": token,
                        "next_probe": short_probe(),
                        "instructions": "Answer next_probe independently without code or tools. Call "
                        f"{tool} with only this new reply and the continuation above."}
            if gap < MIN_GAP:
                metrics.record()
                return {"result": "Inconclusive"}
            metrics.record(ranked[0]["family"], ranked[0]["model"])
            return {"result": f"Likely {ranked[0]['model']}"}


    return server


servers = {
    "/gpt": make_server("WhichGPT", "gpt"),
    "/claude": make_server("WhichClaude", "claude"),
    "": make_server("WhichLLM"),
}


class Website(StaticFiles):
    async def get_response(self, path, scope):
        req = Request(scope)
        response = await super().get_response(path, scope)
        if response.status_code in (301, 307) and req.url.hostname == domain:
            response.headers["location"] = response.headers["location"].replace("http://", "https://", 1)
        if path.startswith("_astro/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


@asynccontextmanager
async def lifespan(app):
    metrics.initialize()
    async with AsyncExitStack() as stack:
        for server in servers.values():
            await stack.enter_async_context(server.session_manager.run())
        yield


async def fallback(request):
    return PlainTextResponse(f"WhichLLM · https://{domain}/mcp")


website = (Mount("/", app=Website(directory="site", html=True))
           if Path("site/index.html").is_file() else Route("/", fallback))

app = Starlette(routes=[
    *(Mount(path, app=server.streamable_http_app()) for path, server in servers.items() if path),
    *servers[""].streamable_http_app().routes,
    website,
], lifespan=lifespan)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=18743)

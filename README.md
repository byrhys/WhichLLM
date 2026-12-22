# WhichLLM

WhichLLM estimates which language model is responding in an MCP-enabled chat.
It compares fresh test replies with a reference set using [Dubias](https://github.com/Ikaleio/dubias).
An estimate cannot prove routing changes or identify who answered an earlier message.

Try the [setup guides](https://whichllm.org/#setup) for ChatGPT, Claude and Gemini.
For the hosted service, use Streamable HTTP at `https://whichllm.org/mcp` with no authentication.
Ask “What model are you using @WhichLLM?”

## Run the MCP server

Use Python 3.13 with timezone data installed. From the repository root on Linux or macOS, run

```sh
cd server
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest test_metrics
python app.py
```

Connect a local MCP client to `http://127.0.0.1:18743/mcp`.
The first start downloads the upstream reference data through lmfpd.
The server reuses bank.bin until you move it aside while the server is stopped.
The website catalog is a separate snapshot and can differ from the latest bank.

Send only test replies, never conversation history or credentials.
Unfinished attempts expire after 15 minutes and are cleared on subsequent requests.
The server records daily aggregate counts in counts.sqlite3 in the working directory or STATE_DIRECTORY.
The public MCP interface has no statistics endpoint.

The default listener is local. Hosted chat clients need a reachable HTTPS endpoint.
Before hosting your own instance, update the domain and allowed hosts in server/app.py.

## License

The MCP server code and documentation in this repository are licensed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) and [third-party licenses](licenses/) for credits and separate terms.
The reference bank is downloaded separately. Provider names and marks belong to their owners.

#!/usr/bin/env python3
import json
import tempfile
import argparse
from pathlib import Path

root=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser();parser.add_argument('--context',type=int);args=parser.parse_args()
state=root/'state/distributed.json'
context=args.context or (json.loads(state.read_text()).get('context',8192) if state.exists() else 8192)
if not 4096<=context<=1048576:raise SystemExit('Invalid Nano context window')
home=root/"codex-home"
home.mkdir(mode=0o700,exist_ok=True)
catalog={"models":[{
 "slug":"nano-local","display_name":"Mistral 5 Nano (LAN only)",
 "description":"Existing NemoChonk Nano GGUF; no alternate provider",
 "default_reasoning_level":"low",
 "supported_reasoning_levels":[{"effort":"low","description":"Low"}],
 "shell_type":"unified_exec","visibility":"list","supported_in_api":True,"priority":1,
 "model_messages":{"instructions_template":"You are Codex, a coding assistant. Use available tools to inspect files, make the requested edits and run tests. Follow user instructions. Use only this local Nano model; do not call any other inference service or delegate to other agents. Report verified results clearly."},
 "include_apps_usage_instructions":False,"supports_reasoning_summary_parameter":False,
 "support_verbosity":False,"truncation_policy":{"mode":"tokens","limit":2500},
 "context_window":context,"max_context_window":context,"experimental_supported_tools":[],
 "input_modalities":["text","image"]}]}
(home/"nano-models.json").write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+"\n")
config='''model = "nano-local"
model_provider = "local_nano"
model_reasoning_effort = "low"
model_context_window = CONTEXT_SIZE
model_catalog_json = CATALOG
web_search = "disabled"
approval_policy = "never"
sandbox_mode = "danger-full-access"
developer_instructions = "The launcher applies an outer macOS sandbox: writes are permitted only in /Users/toru/project/llm and temporary directories; outbound network access is permitted only to loopback. Use only nano-local. Do not invoke other inference services, subagents, external plugins, or web search."

[model_providers.local_nano]
name = "Mistral 5 Nano LAN only"
base_url = "http://127.0.0.1:18080/v1"
wire_api = "responses"
requires_openai_auth = false
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 300000

[analytics]
enabled = false

[feedback]
enabled = false

[agents]
enabled = false

[features]
apps = false
plugins = false
remote_plugin = false
skill_mcp_dependency_install = false
browser_use = false
computer_use = false
image_generation = false
in_app_dictation = false
in_app_voice = false
in_app_updates = false
daemon_auto_start = false
daemon_updates = false
external_agent_memory_import = false
memories = false
multi_agent_v2 = false
statsig_gates = false
api_key_model_discovery = false
step_model_switching = false
unbounded_connection_retries = false
'''.replace('CATALOG',json.dumps(str(home/"nano-models.json"))).replace('CONTEXT_SIZE',str(context))
(home/"config.toml").write_text(config)
(home/"config.toml").chmod(0o600)
profile='''(version 1)
(allow default)
(deny network-outbound)
(allow network-outbound (remote ip "localhost:*"))
(deny file-write*)
(allow file-write*
  (subpath WORKSPACE)
  (subpath "/private/tmp")
  (subpath TEMPDIR)
  (literal "/dev/null")
  (literal "/dev/tty"))
'''.replace('WORKSPACE',json.dumps(str(root.parent))).replace('TEMPDIR',json.dumps(str(Path(tempfile.gettempdir()).resolve())))
(root/'state/nano-only.sb').write_text(profile)
print('Dedicated CODEX_HOME:',home)

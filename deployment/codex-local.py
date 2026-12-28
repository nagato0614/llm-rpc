#!/usr/bin/env python3
"""LAN内のnano-localで、goalsを有効にしてCodex CLIを起動する。"""

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_HOST = "192.168.1.13"
DEFAULT_PORTS = (11434, 1234, 8000, 8080)
TARGET_MODEL = "nano-local"
# LANへ直接接続する。システムのHTTPプロキシにローカルのコードを送らない。
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fail(message):
    raise RuntimeError(message)


def normalize_url(value):
    value = value.rstrip("/")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        fail("接続先は http://ホスト:ポート/v1 の形式で指定してください。")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        fail("URLに認証情報・クエリ・フラグメントは指定できません。")
    if not parsed.path:
        value += "/v1"
    return value


def request(base_url, path, api_key, payload=None, timeout=5):
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base_url + path, data=body, headers=headers)
    try:
        return HTTP.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read(1500).decode("utf-8", errors="replace")
        fail("{}: HTTP {} {}".format(base_url + path, exc.code, detail))
    except (OSError, urllib.error.URLError) as exc:
        fail("{}: {}".format(base_url + path, exc))


def get_models(base_url, api_key):
    with request(base_url, "/models", api_key) as response:
        data = json.load(response)
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        fail(base_url + "/models の応答がOpenAI互換のモデル一覧ではありません。")
    return list(dict.fromkeys(
        item["id"] for item in data["data"]
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
    ))


def is_target_model(model):
    return model == TARGET_MODEL


def select_model(models, requested=None):
    if requested:
        if not is_target_model(requested):
            fail("このスクリプトは nano-local 専用です。別モデルは指定できません。")
        if models is not None and requested not in models:
            fail("モデル {!r} が見つかりません。候補:\n{}".format(requested, "\n".join(models)))
        return requested
    if models is None:
        return TARGET_MODEL
    if TARGET_MODEL in models:
        return TARGET_MODEL
    fail("nano-local が見つかりません。別モデルには切り替えません。候補:\n"
         + "\n".join(models))


def validate_codex_args(arguments):
    # 後置のCLI引数でモデル・プロバイダー・goals設定が上書きされるのを防ぐ。
    for index, argument in enumerate(arguments):
        if argument == "--":
            break
        option = argument.split("=", 1)[0]
        if (option in ("--model", "--oss", "--local-provider", "--remote", "--cloud")
                or argument.startswith("-m")):
            fail("Codex引数 {} は使えません。このスクリプトは nano-local 専用です。"
                 " 正確なIDは -- の前の --model で指定してください。".format(argument))
        value = None
        if argument in ("-c", "--config", "--disable"):
            if index + 1 < len(arguments):
                value = arguments[index + 1]
        elif argument.startswith("--config=") or argument.startswith("--disable="):
            value = argument.split("=", 1)[1]
        elif argument.startswith("-c"):
            value = argument[2:].lstrip("=")
        if value is None:
            continue
        if option == "--disable":
            if "goals" in value.split(","):
                fail("このスクリプトでは goals を無効にできません。")
            continue
        key = re.sub(r"\s+", "", value.split("=", 1)[0]).replace('"', '').replace("'", "")
        if (key in ("model", "review_model", "model_provider", "features", "features.goals")
                or key == "model_providers" or key.startswith("model_providers.")):
            fail("Codex設定 {} はこのスクリプトで固定されています。".format(key))


def discover(api_key, requested=None, list_models=False):
    errors = []
    for port in DEFAULT_PORTS:
        url = "http://{}:{}/v1".format(DEFAULT_HOST, port)
        try:
            models = get_models(url, api_key)
            if models and (list_models or (requested in models if requested else
                                          any(is_target_model(model) for model in models))):
                return url, models
            errors.append(url + ": nano-local がありません。候補: " + ", ".join(models))
        except (RuntimeError, ValueError) as exc:
            errors.append(str(exc))
    fail("LLMサーバーを自動検出できませんでした。\n" + "\n".join(errors)
         + "\n--base-url http://192.168.1.13:ポート/v1 で指定してください。"
         + "\n接続先のLAN待受設定とファイアウォールも確認してください。")


def check_responses(base_url, model, api_key, max_tokens=32):
    payload = {"model": model, "input": "Reply with OK.",
               "stream": True, "max_output_tokens": max_tokens}
    completed = False
    with request(base_url, "/responses", api_key, payload, timeout=120) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            value = line[5:].strip()
            if value == "[DONE]":
                break
            event = json.loads(value)
            kind = event.get("type")
            if kind in ("error", "response.failed", "response.incomplete"):
                fail("Responses APIの確認に失敗しました: " + json.dumps(event, ensure_ascii=False))
            if kind == "response.completed":
                completed = True
                break
    if not completed:
        fail("Responses APIのストリーミング完了イベントを確認できませんでした。"
             " サーバーの /v1/responses 対応を確認してください。")


def main():
    parser = argparse.ArgumentParser(
        description="192.168.1.13のnano-localで、/goalを有効にしてCodex CLIを起動します。",
        epilog="Codexへの引数は -- の後に指定します。例: -- -C ~/project/my-app")
    parser.add_argument("--base-url", default=os.environ.get("LOCAL_LLM_BASE_URL"),
                        help="APIのURL。未指定時は代表的な4ポートから検出")
    parser.add_argument("--model", help="モデルID（nano-local 固定。通常は指定不要）")
    parser.add_argument("--list-models", action="store_true", help="モデル一覧を表示して終了")
    parser.add_argument("--check", action="store_true", help="Responses APIの推論・配信を確認して終了")
    parser.add_argument("--kv-reuse", action="store_true", help="専用中継向け100K/95K設定（start-codex-nano.sh用）")
    parser.add_argument("--dry-run", action="store_true", help="起動コマンドを表示して終了")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    codex_args = argv[split + 1:]
    validate_codex_args(codex_args)
    if args.model:
        select_model(None, args.model)
    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    if os.environ.get("LOCAL_LLM_MODEL"):
        print("LOCAL_LLM_MODEL は無視します。このスクリプトは nano-local 専用です。",
              file=sys.stderr)

    if args.base_url:
        base_url = normalize_url(args.base_url)
        # 明示URLのdry-runは接続せずに確認できる。実起動時は必ず一覧を検証する。
        models = None if args.dry_run and not args.list_models else get_models(base_url, api_key)
    else:
        base_url, models = discover(api_key, args.model, args.list_models)
    if args.list_models:
        print("接続先: " + base_url)
        print("\n".join(models) if models else "利用可能なモデルがありません。")
        return 0 if models else 1
    model = select_model(models, args.model)
    if args.check:
        check_responses(base_url, model, api_key, 512 if args.kv_reuse else 32)
        print("接続・推論確認OK: {} ({})".format(model, base_url))
        return 0

    codex = shutil.which("codex")
    if not codex:
        fail("Codex CLIが見つかりません。codexをPATHに追加してください。")
    provider = {"name": "LAN LLM", "base_url": base_url, "wire_api": "responses",
                "requires_openai_auth": False, "supports_websockets": False}
    if api_key:
        provider["env_key"] = "LOCAL_LLM_API_KEY"
    window, threshold = (100000, 95000) if args.kv_reuse else (500000, 450000)
    if args.kv_reuse:
        provider["stream_idle_timeout_ms"] = 2400000
    command = [codex, "--no-daemon", "-c", 'model_provider="lan_llm"',
               "-c", "features.goals=true",
               "-c", "review_model=" + json.dumps(model),
               "-c", 'sandbox_mode="workspace-write"',
               "-c", "sandbox_workspace_write.network_access=true",
               "-c", 'model_reasoning_effort="low"',
               "-c", f"model_context_window={window}",
               "-c", f"model_auto_compact_token_limit={threshold}"]
    # JSONの文字列はTOMLの基本文字列としても有効。シェルのevalは使わない。
    for key, value in provider.items():
        command += ["-c", "model_providers.lan_llm.{}={}".format(key, json.dumps(value, ensure_ascii=False))]
    command += ["--model", model] + codex_args
    if args.dry_run:
        print(shlex.join(command))
        return 0
    print("接続先: {} / モデル: {}".format(base_url, model), file=sys.stderr, flush=True)
    os.execv(codex, command)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print("エラー: " + str(exc), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)

# Nano RPC workspace

- The version-controlled fork is `nano-rpc/src-cache`, with `origin` set to `https://github.com/nagato0614/llm-rpc.git` and shared branch `main`.
- The user has authorized committing and pushing completed code, documentation, and tooling changes to this fork after each task. Routine commits and pushes do not need another confirmation. Discussion-only tasks do not require empty commits.
- Compare fork changes with the fixed tag `nano-rpc-base`. Follow the fork's own `AGENTS.md`; do not push or post to the upstream project as part of routine work.
- Runtime scripts and presets remain outside the checkout. Keep their authorized edits synchronized with the tracked copies under `nano-rpc/src-cache/deployment/` before committing. Exclude models, credentials, logs, caches, builds, generated Codex homes, and runtime state.
- Check the Linux working tree before synchronizing `main`, use fast-forward-only updates, and do not discard unrelated changes or restart inference just for Git synchronization.
- Use only the provided local Nano for actual inference and agent smoke tests. Keep inference APIs and RPC on loopback, with LAN SSH tunnels between machines.
- The proposed Linux-local cache-control redesign is not implemented or authorized by the repository-sharing task.

# Nano MXFP4 long-read evaluation profiles

These opt-in profiles are for isolated evaluation only. The default launcher still
uses the normal stable lease. No persistent service, model, or preset is changed.

On the Linux host prepare a fresh directory named long-<id> under
~/project/llm/nano-mac-rpc. Copy the deployment subtree there. Follow MTP-FS.md
for the FS binaries and matching draft.gguf, placing the draft in this private
directory. The lease checks the draft hash, FS hashes, service state, CUDA
occupancy, slot, effective arguments and loaded shared libraries. All profiles
require this same preflight. Leave the normal service alone if it is in use.

On the Mac, set NANO_READ_RUN to the private directory basename in the evaluation
process only. Invoke start-codex-nano.sh with --profile stable, --profile mtp1
or --profile mtp2 followed by exec and the isolated runner arguments. The runner
must supply separate HOME, CODEX_HOME, working directory, OS isolation, and
private grading. The launcher alone does not provide file isolation. The server
listens on Linux loopback port 19371, with a loopback SSH forward and a single
lease released at EOF. Do not enable experimental KV reuse.

Keep the private run directory outside Git. The .actual and .maps files record
the server PID and runtime configuration. The .resources samples use system CPU,
GPU, available RAM and instantaneous PCIe rates. The .positions file samples
cumulative speculation counters after request completion. Join counter snapshots
by PID and cumulative proposed tokens. Missing boundaries imply unknown per-request
positions. Never attribute the previous completed rate to the current generation.

The measured run used the 0326dfde base with temporary slot-save and process
capture hooks in the private mtp_fs.py copy. The portable lease here contains
those hooks directly and restricts its root to a private long-* directory.

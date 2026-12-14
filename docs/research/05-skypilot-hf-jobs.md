# Research 05: SkyPilot and Hugging Face Jobs (launch + cost APIs)

Researched 2026-12-14. Primary sources only. Nothing was launched, no accounts, no credentials.

## Summary

- Both can back a rplat compute adapter.
- Cost BEFORE running:
  - SkyPilot: `dryrun=True` / `sky launch --dryrun` runs the optimizer, `sky gpus list` shows $/hr. Cost is per instance type, so the estimate is (hourly price x our own duration guess). Needs cloud credentials configured to see priced options.
  - HF Jobs: a fixed per-flavor price table, available via `list_jobs_hardware()`. `unit_cost_usd` is a price per `unit_label`, and the HF example shows `unit_cost_usd=0.000167, unit_label='minute'`, so it is NOT hourly. Estimate = `unit_cost_usd` x timeout expressed in `unit_label` units. Timeout is a hard cap, so max spend is known up front.
- HF Jobs is simpler for a cost gate: fixed prices, hard timeout, no cluster to leak. SkyPilot is wider (RunPod, many clouds) but clusters keep billing until autostop or down.

## Findings

### SkyPilot

- Python SDK is async via request IDs. Most calls return a future, resolved with `sky.get(request_id)` or `sky.stream_and_get(request_id)`. Also `sky.api_status()` and `sky.api_cancel(request_id)`. Programs written for v0.8 or older need updating. Source: [SDK reference](https://docs.skypilot.ai/en/latest/reference/api.html)
- Latest GitHub release at research time: v0.15.0rc1 (2026-12-01), latest non-rc seen: v0.14.3 (2026-11-16). Source: [releases](https://github.com/skypilot-org/skypilot/releases)
- `sky.launch(task, cluster_name=None, retry_until_up=False, idle_minutes_to_autostop=None, wait_for=None, dryrun=False, down=False, backend=None, optimize_target=COST, ...)`. `dryrun` means "do not actually launch the cluster". `down=True` tears down after jobs finish. Source: [sdk.py](https://github.com/skypilot-org/skypilot/blob/master/sky/client/sdk.py)
- `sky.exec(task, cluster_name=None, dryrun=False, down=False, backend=None)`: runs only the `run` commands on an existing UP cluster, no provisioning or setup. Source: [SDK reference](https://docs.skypilot.ai/en/latest/reference/api.html)
- `sky.status(cluster_names=None, refresh=..., all_users=False, ...)`: statuses INIT, UP, STOPPED. Use `refresh` if autostop is in play since the cache can be stale. Source: [SDK reference](https://docs.skypilot.ai/en/latest/reference/api.html)
- `sky.down(cluster_name, purge=False, ...)`: deletes all resources, billing stops, disk data lost. `purge=True` can leave leaked cloud resources. Source: [SDK reference](https://docs.skypilot.ai/en/latest/reference/api.html)
- `sky.autostop(cluster_name, idle_minutes, wait_for=None, down=False, ...)`. Idle means no pending or running jobs. Source: [sdk.py](https://github.com/skypilot-org/skypilot/blob/master/sky/client/sdk.py)
- `sky.optimize(dag, minimize=COST, ...)` returns the optimized DAG as YAML (request ID, resolve with `sky.get`). Raises `ResourcesUnavailableError` or `NoCloudAccessError`. Source: [sdk.py](https://github.com/skypilot-org/skypilot/blob/master/sky/client/sdk.py)
- `sky.cost_report(days=None)` (default 30 days) returns per-cluster dicts: `name`, `launched_at`, `duration` (seconds up), `num_nodes`, `resources`, `usage_intervals`, `total_cost` (float). Includes downed clusters. Docs say the estimate comes from the local status cache and may be inaccurate with autostop or `use_spot`, or if stopped in the cloud console. This is AFTER-the-fact only, and an estimate, not the cloud bill. Source: [sdk.py](https://github.com/skypilot-org/skypilot/blob/master/sky/client/sdk.py), [CLI reference](https://docs.skypilot.ai/en/latest/reference/cli.html)
- CLI `sky launch`: `--dryrun` ("do not actually run the job"), `--down` (autodown after jobs finish, or after idle time if `-i` set; not torn down on provisioning/setup errors), `-i/--idle-minutes-to-autostop` (unset means no autostop), `--wait-for` (`jobs_and_ssh` default, `jobs`, `none`). Source: [CLI reference](https://docs.skypilot.ai/en/latest/reference/cli.html)
- `sky show-gpus` is deprecated, use `sky gpus list`. Flags: `-a/--all`, `--infra` (e.g. `aws` or `aws/us-east-1`), `--all-regions` (price and instance details across regions and clouds), `-o table|json`. Without a region, price shown is the lowest across regions, for on-demand and spot. `json` output is useful for an adapter. Source: [CLI reference](https://docs.skypilot.ai/en/latest/reference/cli.html)
- `sky cost-report`: `--days` (default 30, 0 = all), `-o table|json`. Marked experimental. Source: [CLI reference](https://docs.skypilot.ai/en/latest/reference/cli.html)
- Task YAML: `resources` (`infra` e.g. `aws/us-east-1`, `accelerators` e.g. `H100:8`, `use_spot`, `autostop` with `idle_minutes`/`down`/`wait_for`, `any_of`), `setup`, `run`, `workdir`, `envs`, `secrets` (redacted in dashboard, passed at launch with `--secret`). `sky.Resources` also has `max_hourly_cost`, a price cap applied to the chosen pricing mode. Source: [YAML spec](https://docs.skypilot.ai/en/latest/reference/yaml-spec.html), [SDK reference](https://docs.skypilot.ai/en/latest/reference/api.html)
- Clouds: `sky check` lists AWS, GCP, Azure, OCI, Lambda, Modal, Nebius, RunPod, Paperspace, Fluidstack, Cudo, Shadeform, IBM, SCP, Seeweb, vSphere, Kubernetes, Slurm, among others. RunPod is supported but marked "Community Maintained". Install: `pip install "skypilot[runpod]"`, plus `runpod>=1.6.1` and `runpod config`. Source: [installation](https://docs.skypilot.ai/en/latest/getting-started/installation.html)
- Cost before launch, summarized: run `launch(..., dryrun=True)` (or `optimize`) to get the chosen cloud, region, instance and hourly price, and `gpus list -o json` for a price table. Then multiply by an expected duration. The docs fetched do not show a single "estimated total" field, so the adapter must compute hours x price itself. Set `idle_minutes_to_autostop` with `down=True` so a forgotten cluster cannot bill indefinitely.

### Hugging Face Jobs

- `huggingface_hub` latest release at research time: v2.7.0 (2026-12-10). Source: [releases](https://github.com/huggingface/huggingface_hub/releases)
- API: `run_job(*, image, command, env, secrets, flavor, timeout, scheduling_timeout, attempts, name, labels, volumes, ..., namespace, token) -> JobInfo`; `run_uv_job(script, script_args=, dependencies=, flavor=, timeout=, ...)` (UV support is labeled experimental); `inspect_job(job_id)`; `fetch_job_logs(job_id)` (iterator of lines); `cancel_job(job_id)`; also `list_jobs`, `wait_for_job`, `fetch_job_metrics`, `rerun_job`. Job stages include COMPLETED, CANCELED, ERROR, DELETED. Source: [Jobs guide](https://huggingface.co/docs/huggingface_hub/guides/jobs), [hf_api.py](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/hf_api.py)
- Flavors (a sample, see links for the full table): `cpu-basic` $0.01/hr, `t4-small` $0.40/hr, `l4x1` $0.80/hr, `a10g-small` $1.00/hr, `l40sx1` $1.80/hr, `a100-large` $2.50/hr, `rtx-pro-6000` $2.75/hr, `h200` $5.00/hr (up to `h200x8` $40.00/hr). Source: [pricing page](https://huggingface.co/docs/hub/jobs-pricing), [Jobs guide](https://huggingface.co/docs/huggingface_hub/guides/jobs)
- Pre-launch cost: `list_jobs_hardware()` (CLI `hf jobs hardware`, HTTP `GET /api/jobs/hardware`) returns `JobHardwareInfo` with `name`, `unit_cost_usd`, `unit_label`, and `availability` (`available`, `low`, `not_available`). So the price is machine readable before launch. Source: [hf_api.py](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/hf_api.py), [pricing page](https://huggingface.co/docs/hub/jobs-pricing)
- Billing: per minute, only while the Job is Starting or Running, nothing during build. Failing running Jobs get suspended and billing stops. Source: [pricing page](https://huggingface.co/docs/hub/jobs-pricing)
- Requirements: available to any user or org with a positive credit balance. PRO, Team and Enterprise monthly credits count toward that balance. So a paid plan is not strictly required, but credits are. Source: [pricing page](https://huggingface.co/docs/hub/jobs-pricing)
- Timeout: default 30 minutes. `timeout` takes seconds or strings like `2h`, `30m`, `1d`. Reaching timeout stops the Job and its billing. `scheduling_timeout` (5 seconds to 1 day) bounds waiting for hardware. Source: [Jobs guide](https://huggingface.co/docs/huggingface_hub/guides/jobs), [pricing page](https://huggingface.co/docs/hub/jobs-pricing)
- Secrets: `secrets={"NAME": "value"}`, "encrypted server side". `env` is for non-secret values. Source: [Jobs guide](https://huggingface.co/docs/huggingface_hub/guides/jobs)
- Spend tracking: usage is on the Billing page under "Compute Usage"; org and resource-group admins can set monthly spend limits (resource groups are Enterprise). Source: [pricing page](https://huggingface.co/docs/hub/jobs-pricing)
- Estimate formula for rplat: `unit_cost_usd x (timeout expressed in unit_label units)`. For `unit_label='minute'` that is `unit_cost_usd x timeout_minutes`; always read `unit_label` and convert, never assume hourly. Doc example: 10 billable minutes on `a10g-small` is approximately $0.17. Source: [pricing page](https://huggingface.co/docs/hub/jobs-pricing)

## Recommendation

- Build the compute slot interface around a `CostEstimate` (unit price, unit label, max duration, max spend, source, assumptions) produced BEFORE launch, and require Chi's approval of that number.
- HF Jobs adapter first for GPU work: `list_jobs_hardware()` gives the rate, a mandatory `timeout` gives a hard max spend (rate x timeout). Refuse to launch without an explicit timeout (default 30 minutes is easy to forget).
- SkyPilot adapter second, for RunPod and other clouds: estimate from `launch(dryrun=True)` or `gpus list -o json` times a declared duration. Always set `idle_minutes_to_autostop` plus `down=True`, and add a watcher that calls `sky.status` and `sky.down` past a deadline. Treat `cost_report` as a post-hoc estimate only.
- Record the estimate and the approval alongside the job ID in the store, then compare to actuals later (`cost_report` or the HF Billing page).

## Still unknown

- Exact `JobInfo` fields in v2.7.0 for cost (is there a per-job cost, or only the Billing page?). Not confirmed.
- Whether `GET /api/jobs/hardware` works without a token (the client sends token headers). Not tested.
- Whether `dryrun=True` in `sky.launch` returns a machine-readable price (the fetched docs say only that nothing is launched). Needs a hands-on check once credentials exist. Whether the dryrun needs any cloud credentials at all is also unconfirmed.
- RunPod support is "Community Maintained", so its reliability and price accuracy in SkyPilot are unverified.
- Whether v0.15.0rc1 changes any of the SDK signatures above (signatures were read from the master branch of sdk.py, not a pinned tag).
- HF credit purchase flow and minimum top-up were not checked (billing pages need login).
- SkyPilot's own request-ID docs page beyond the API reference (e.g. a dedicated async guide) was not read.

## Links

- https://docs.skypilot.ai/en/latest/reference/api.html
- https://docs.skypilot.ai/en/latest/reference/cli.html
- https://docs.skypilot.ai/en/latest/reference/yaml-spec.html
- https://docs.skypilot.ai/en/latest/getting-started/installation.html
- https://github.com/skypilot-org/skypilot/blob/master/sky/client/sdk.py
- https://github.com/skypilot-org/skypilot/releases
- https://huggingface.co/docs/huggingface_hub/guides/jobs
- https://huggingface.co/docs/hub/jobs
- https://huggingface.co/docs/hub/jobs-pricing
- https://huggingface.co/docs/hub/jobs-overview
- https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/hf_api.py
- https://github.com/huggingface/huggingface_hub/releases

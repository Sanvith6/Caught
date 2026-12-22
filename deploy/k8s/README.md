# Kubernetes / `llm-d` Starter Pack (`deploy/k8s/`)

Deploy **Caught-Oblivious `v1.1.1`** into Kubernetes or `llm-d` `InferencePool` worker pods in 5 minutes with zero fork of vLLM.

## Layering Boundary

| Layer | Responsibility | Component |
| :--- | :--- | :--- |
| **Cluster / Gateway** | TLS termination, auth, request routing, HMAC `cache_salt` injection, blocking external `/metrics` & `/load` | Kubernetes Gateway API / `llm-d` EPP / [`docs/gateway/`](../../docs/gateway/README.md) |
| **In-Pod VRAM** | Per-tenant KV-Cgroups eviction isolation, exogenous DP lease rebalancing, zero-PII Sentinel sandboxing | `Caught-Oblivious` (`VLLM_PLUGINS=caught_kv`) |

## 5-Minute Rollout

1. **Build the multi-arch extension image** (works on `linux/amd64` and `linux/arm64`):
   ```bash
   docker build -f deploy/k8s/Dockerfile.vllm-caught -t ghcr.io/your-org/vllm-caught:1.1.1 .
   ```
2. **Pre-flight validate your sizing** before rollout:
   ```bash
   caught-check --validate-sizing --total-blocks 2048 --peak-active-blocks 205 --median-turn-ms 20000
   ```
3. **Apply ConfigMap, NetworkPolicy, and ServiceMonitor:**
   ```bash
   kubectl apply -f deploy/k8s/configmap.yaml
   kubectl apply -f deploy/k8s/networkpolicy.yaml
   kubectl apply -f deploy/k8s/servicemonitor.yaml
   ```
4. **Patch your vLLM `Deployment`** using Kustomize strategic merge ([`deployment-patch.yaml`](deployment-patch.yaml)) and ensure `/metrics` is isolated from external tenant ingress.
5. **Import [`grafana-dashboard.json`](grafana-dashboard.json)** into Grafana to monitor pool conservation, Sentinel lock tracks, fallback alerts (`> 0`), cross-tenant evictions (target `0`), DP epochs, and prefix-cache hit rate.

## Zero-PII Telemetry Guarantee

All exported Prometheus series are prefixed with `caught_oblivious_` and kept intact even if upstream `unregister_vllm_metrics()` runs. Atomic snapshot flushes (`schema_version: "1.1.1"`) are chained onto `SIGTERM` and `SIGINT` so fast `EngineCore` exits still persist final telemetry.

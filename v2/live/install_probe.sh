#!/usr/bin/env bash
# Copies a gRPC health-check client into the aegis-probe pod (the service images do not contain one).
# Apple Silicon -> arm64 binary; Intel Mac / Linux x86 -> amd64.
set -uo pipefail
ARCH=$(uname -m); case "$ARCH" in arm64|aarch64) A=arm64;; *) A=amd64;; esac
REPO=https://github.com/grpc-ecosystem/grpc-health-probe/releases
ok=0
for url in "$REPO/latest/download/grpc_health_probe-linux-$A" "$REPO/download/v0.4.53/grpc_health_probe-linux-$A" "$REPO/download/v0.4.53/grpc-health-probe-linux-$A"; do
  echo "trying $url"
  if curl -fL -o /tmp/grpc_health_probe "$url"; then ok=1; break; fi
done
[ "$ok" = 1 ] || { echo "download failed: open $REPO in a browser, copy the linux-$A asset link and curl it to /tmp/grpc_health_probe"; exit 1; }
chmod +x /tmp/grpc_health_probe
kubectl cp /tmp/grpc_health_probe aegis-probe:/tmp/grpc_health_probe
kubectl exec aegis-probe -- chmod +x /tmp/grpc_health_probe
kubectl cp "$(dirname "$0")/probe.sh" aegis-probe:/tmp/probe.sh
kubectl exec aegis-probe -- /tmp/grpc_health_probe -addr=cartservice:7070 -connect-timeout 2s -rpc-timeout 2s && echo "probe client OK"
kubectl exec aegis-probe -- sh /tmp/probe.sh cartservice:7070 frontend:80 redis-cart:6379 && echo "probe script OK"

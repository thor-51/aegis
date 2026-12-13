#!/usr/bin/env bash
# Creates a kind cluster with Online Boutique, metrics-server, Chaos Mesh and a probe pod.
# Needs: docker (>= 8 GB memory for Docker Desktop), kind, kubectl, helm.   Untested on your machine: read the output.
set -euo pipefail
kind create cluster --name aegis
kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/main/release/kubernetes-manifests.yaml
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
helm repo add chaos-mesh https://charts.chaos-mesh.org
helm repo update
helm install chaos-mesh chaos-mesh/chaos-mesh -n chaos-mesh --create-namespace \
  --set chaosDaemon.runtime=containerd --set chaosDaemon.socketPath=/run/containerd/containerd.sock
# the default 128Mi limits OOM-kill cartservice (and others) on this cluster
for d in adservice cartservice checkoutservice currencyservice emailservice frontend paymentservice productcatalogservice recommendationservice shippingservice; do
  kubectl set resources deployment/$d --limits=memory=$([ $d = adservice ] && echo 512Mi || echo 256Mi)
done
kubectl run aegis-probe --image=curlimages/curl --restart=Never --command -- sleep infinity
kubectl wait --for=condition=available deployment --all --timeout=900s || echo 'some deployments not ready yet: wait a few minutes and check kubectl get pods'
kubectl wait --for=condition=ready pod/aegis-probe --timeout=120s
echo "Cluster ready. Next: see live/README.md, step 3."

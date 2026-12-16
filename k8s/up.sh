#!/usr/bin/env bash
# Local Kubernetes deployment on kind: cluster, image, secret from .env, manifests, then wait until ready.
# Chat page: http://localhost:8080   ·   Tear down: kind delete cluster --name coastal
set -euo pipefail
cd "$(dirname "$0")/.."

kind get clusters | grep -qx coastal || kind create cluster --config k8s/kind-config.yaml

# metrics-server: CPU/memory metrics for the HorizontalPodAutoscaler (k8s/hpa.yaml).
# kind's kubelets use self-signed certificates, so metrics-server must skip their TLS check (local cluster only).
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl -n kube-system get deployment metrics-server -o jsonpath='{.spec.template.spec.containers[0].args}' \
  | grep -q -- --kubelet-insecure-tls \
  || kubectl -n kube-system patch deployment metrics-server --type=json \
       -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
docker build -t coastal-risk-assistant:latest .
kind load docker-image coastal-risk-assistant:latest --name coastal

kubectl apply -f k8s/namespace.yaml
# keys go straight from .env into a Kubernetes Secret; they are never written into a manifest
kubectl -n coastal create secret generic api-keys --from-env-file=.env --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -k k8s/
kubectl -n coastal rollout status statefulset/qdrant --timeout=180s
kubectl -n coastal wait --for=condition=complete job/index-qdrant --timeout=300s
kubectl -n coastal rollout restart deployment/api         # pick up a rebuilt image / new secret
kubectl -n coastal rollout status deployment/api --timeout=300s
kubectl -n coastal rollout status deployment/mcp --timeout=180s
kubectl -n coastal get pods
kubectl -n coastal get hpa api
echo "Chat page: http://localhost:8080"

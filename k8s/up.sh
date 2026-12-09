#!/usr/bin/env bash
# Local Kubernetes deployment on kind: cluster, image, secret from .env, manifests, then wait until ready.
# Chat page: http://localhost:8080   ·   Tear down: kind delete cluster --name coastal
set -euo pipefail
cd "$(dirname "$0")/.."

kind get clusters | grep -qx coastal || kind create cluster --config k8s/kind-config.yaml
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
echo "Chat page: http://localhost:8080"

#!/usr/bin/env bash
set -euo pipefail

RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-rg-sl-vehicle-auditor}"
LOCATION="${AZURE_LOCATION:-eastasia}"
ACR_NAME="${AZURE_ACR_NAME:-acrslauditor2026}"
ENV_NAME="${AZURE_ACA_ENV:-env-sl-auditor}"
APP_NAME="${AZURE_ACA_APP:-sl-vehicle-auditor}"
IMAGE_URI="${IMAGE_URI:-ghcr.io/skbj2003/sl-vehicle-auditor:latest}"

az provider register --namespace Microsoft.ContainerRegistry --wait
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

az group create --name "$RESOURCE_GROUP" --location "$LOCATION"

az acr create \
  --resource-group "$RESOURCE_GROUP" \
  --name "$ACR_NAME" \
  --sku Basic \
  --admin-enabled true

az containerapp env create \
  --name "$ENV_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION"

az containerapp create \
  --name "$APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --environment "$ENV_NAME" \
  --image "$IMAGE_URI" \
  --target-port 8501 \
  --ingress external \
  --min-replicas 1 \
  --max-replicas 2 \
  --cpu 1.0 \
  --memory 2.0Gi

APP_URL=$(az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" --query "properties.configuration.ingress.fqdn" -o tsv)
echo "Deployed Azure Container App URL: https://${APP_URL}"

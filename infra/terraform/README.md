# AWS deployment (Terraform)

One `t3.small` EC2 instance runs the same Compose stack as locally (Qdrant + API), pulling the API image from ECR.
Estimated cost: about **$15–20 per month** in eu-north-1 while it runs (instance + 20 GB disk + public IP), plus
Claude API usage. `terraform destroy` removes everything. Not deployed by default.

| Resource | Why |
|---|---|
| ECR repository (scan on push, keep last 5) | the API image |
| EC2 + IAM instance profile | pulls from ECR, reads only `/coastal-risk-assistant/*` parameters, reachable via SSM Session Manager (no SSH, IMDSv2 only, encrypted disk) |
| Security group | ports 80 and 8000 (the same API; 80 for networks that block 8000), from `allowed_cidr` |
| AWS Budget | e-mail at 80% forecast and 100% actual of the monthly budget |

Secrets never go through Terraform state: store them once in SSM Parameter Store as SecureString.

```bash
aws ssm put-parameter --type SecureString --name /coastal-risk-assistant/ANTHROPIC_API_KEY --value "..."
aws ssm put-parameter --type SecureString --name /coastal-risk-assistant/LANGFUSE_PUBLIC_KEY --value "..."
aws ssm put-parameter --type SecureString --name /coastal-risk-assistant/LANGFUSE_SECRET_KEY --value "..."

cd infra/terraform
terraform init
terraform apply -target=aws_ecr_repository.api -var alert_email=you@example.com   # 1. the registry
# 2. push the image (from the repo root)
REPO=$(terraform -chdir=infra/terraform output -raw ecr_repository_url)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
docker build --platform linux/amd64 -t "$REPO:latest" . && docker push "$REPO:latest"
terraform apply -var alert_email=you@example.com                                     # 3. everything else
terraform output api_url
```

## Continuous deployment (after the first apply)

`cd.tf` creates a GitHub **OIDC** identity provider and a role that only the `main` branch of this repository can
assume: GitHub Actions gets short-lived AWS credentials, so no AWS keys are stored in GitHub. The role may only
push to the ECR repository and send the restart command to this instance (SSM). Set three repository variables:

```bash
gh variable set AWS_DEPLOY_ROLE_ARN --body "$(terraform -chdir=infra/terraform output -raw github_deploy_role_arn)"
gh variable set AWS_INSTANCE_ID     --body "$(terraform -chdir=infra/terraform output -raw instance_id)"
gh variable set AWS_REGION          --body eu-north-1
```

From then on every push to `main` that passes lint, tests, the Docker check, the evaluation gate and the Terraform
check is built for linux/amd64, pushed to ECR (tagged with the commit) and rolled out on the instance.
The public API is protected by a per-IP rate limit (10 questions/min) and a daily LLM spend cap
(`DAILY_BUDGET_USD`, default $1), on top of the AWS budget alert.

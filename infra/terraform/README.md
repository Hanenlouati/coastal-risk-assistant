# AWS deployment (Terraform)

One `t3.small` EC2 instance runs the same Compose stack as locally (Qdrant + API), pulling the API image from ECR.
Estimated cost: about **$15–20 per month** in eu-south-1 while it runs (instance + 20 GB disk + public IP), plus
Claude API usage. `terraform destroy` removes everything. Not deployed by default.

| Resource | Why |
|---|---|
| ECR repository (scan on push, keep last 5) | the API image |
| EC2 + IAM instance profile | pulls from ECR, reads only `/coastal-risk-assistant/*` parameters, reachable via SSM Session Manager (no SSH, IMDSv2 only, encrypted disk) |
| Security group | port 8000 only, from `allowed_cidr` |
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

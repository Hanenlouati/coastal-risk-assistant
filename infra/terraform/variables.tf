variable "region" {
  description = "AWS region (eu-north-1 = Stockholm: the home region of a new Free-plan account)"
  type        = string
  default     = "eu-north-1"
}

variable "instance_type" {
  description = "2 GB RAM is enough for Qdrant (~1,200 vectors), the embedder and the API"
  type        = string
  default     = "t3.small"
}

variable "allowed_cidr" {
  description = "Who may call the API on ports 80 and 8000; restrict to your IP for a private demo"
  type        = string
  default     = "0.0.0.0/0"
}

variable "image_tag" {
  description = "Tag of the API image pushed to ECR"
  type        = string
  default     = "latest"
}

variable "monthly_budget_usd" {
  description = "AWS Budgets alert threshold"
  type        = number
  default     = 15
}

variable "alert_email" {
  description = "Where budget alerts are sent"
  type        = string
}

variable "github_repo" {
  description = "owner/name of the repository whose main branch may deploy (GitHub OIDC)"
  type        = string
  default     = "Hanenlouati/coastal-risk-assistant"
}

variable "github_ids" {
  description = "Numeric owner and repository ids: GitHub's OIDC subject now includes them (immutable, so a re-created repo with the same name cannot deploy)"
  type        = object({ owner_id = string, repo_id = string })
  default     = { owner_id = "94170592", repo_id = "1490093708" }
}

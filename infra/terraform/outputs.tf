output "api_url" {
  description = "Interactive API docs"
  value       = "http://${aws_instance.app.public_ip}:8000/docs"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "instance_id" {
  description = "aws ssm start-session --target <id> to open a shell"
  value       = aws_instance.app.id
}

output "github_deploy_role_arn" {
  description = "Set as the GitHub repository variable AWS_DEPLOY_ROLE_ARN"
  value       = aws_iam_role.github_deploy.arn
}

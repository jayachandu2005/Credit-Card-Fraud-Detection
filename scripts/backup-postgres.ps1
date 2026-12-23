$ErrorActionPreference = "Stop"
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$output = "fraudshield-backup-$timestamp.sql"

docker compose exec -T postgres pg_dump -U fraudshield -d fraudshield | Set-Content -Encoding ascii $output
Write-Output "Database backup created: $output"

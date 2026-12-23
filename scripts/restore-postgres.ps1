param(
    [Parameter(Mandatory=$true)]
    [string]$BackupFile
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $BackupFile)) {
    throw "Backup file not found: $BackupFile"
}

docker compose exec -T postgres sh -lc "dropdb --if-exists --force -U fraudshield fraudshield"
docker compose exec -T postgres sh -lc "createdb -U fraudshield fraudshield"
Get-Content $BackupFile -Raw | docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U fraudshield -d fraudshield
Write-Output "Database restored from: $BackupFile"
